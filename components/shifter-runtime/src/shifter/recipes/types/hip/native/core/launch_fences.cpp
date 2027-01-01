// The fence scopes of launches that acquire for themselves.
//
// HIP puts a system-scope acquire on every kernel packet. It empties the caches in front of the card's memory, and with them the weights a
// read-ahead has just brought in: 1.0 ms of a 13.1 ms verification round of Qwen4. A link of a chain that is launched without the barrier
// reads nothing its predecessors write before its own wait, and that wait acquires (vector and scalar caches), so its packet needs none; its
// release need only reach the agent. These are the scopes of Radiance's own packet writer (core/device/aql.cpp, Apache-2.0, see NOTICE).
//
// The arguments of a queue that carries such launches move with them: HIP leaves them in host memory on this card (it ignores
// HIP_FORCE_DEV_KERNARG here), so every wave would fetch them across the link. As in the same packet writer, each packet of the queue has a
// slot in the card's memory; the arguments are copied there, and the card's host data path is flushed in front of the doorbell.
//
// HIP has no setting for this. The packet is complete, and the packet processor has not been told of it, when HIP rings the queue's
// doorbell on the launching thread; the header is rewritten there. The doorbell is reached through the HSA runtime's tool interface: this
// library names itself in HSA_TOOLS_LIB, and OnLoad receives the runtime's function table.
#include "shifter/native/host/hip_overrides.h"
#include "shifter/recipes/types/hip/native/core/chain.h"

#define AMD_INTERNAL_BUILD      // the header of an installed runtime: its includes lie beside it
#include <hsa/hsa_api_trace.h>
#include <hsa/hsa_ven_amd_loader.h>

#include <immintrin.h>

#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

namespace shifter_native::pdl::chain {
namespace {

constexpr int kQueues = 256;
constexpr std::size_t kSlot = 1024;     // no argument fetch shares a cache line with the next slot
struct Queue {
    std::atomic<hsa_queue_t*> queue{nullptr};
    std::uint64_t doorbell = 0;
    hsa_agent_t agent{};
    // Held from the reservation of a packet to its doorbell. HIP locks a stream, but several streams share a queue, and the packet is valid
    // before HIP rings: a doorbell of another thread in between would give the card a link without its record, and the links behind it
    // would wait for ever. It also guards what follows.
    std::mutex writing;
    bool tried = false;
    std::byte* arguments = nullptr;     // a slot for each packet, in the card's memory
    volatile std::uint32_t* flush = nullptr;
    std::unordered_map<std::uint64_t, std::uint32_t> sizes;     // argument bytes by kernel object
} queues[kQueues];
std::atomic<int> queue_count{0};
std::atomic<bool> installed{false};
thread_local bool own_acquire = false;
thread_local bool has_record = false;
thread_local std::byte record[32];
thread_local Queue* held = nullptr;         // the queue this thread has reserved packets on and not rung yet
thread_local std::uint64_t unseen = 0;      // how many: its write index does not count them yet
constexpr std::size_t kRecordAt = 992;      // RAD_CHAIN_KARG_OFF of r4d_chain.h

decltype(hsa_queue_create)* create_queue = nullptr;
decltype(hsa_queue_add_write_index_screlease)* add_index = nullptr;
decltype(hsa_queue_load_write_index_relaxed)* load_index = nullptr;
decltype(hsa_signal_store_screlease)* store_release = nullptr;
decltype(hsa_signal_store_relaxed)* store_relaxed = nullptr;
CoreApiTable* core_api = nullptr;
AmdExtTable* amd_api = nullptr;

hsa_status_t on_create(hsa_agent_t agent, std::uint32_t size, hsa_queue_type32_t type, void (*callback)(hsa_status_t, hsa_queue_t*, void*),
                       void* data, std::uint32_t private_bytes, std::uint32_t group_bytes, hsa_queue_t** queue) {
    const auto status = create_queue(agent, size, type, callback, data, private_bytes, group_bytes, queue);
    if (status == HSA_STATUS_SUCCESS) {
        const auto doorbell = (*queue)->doorbell_signal.handle;
        // A destroyed queue's doorbell may come back with a new queue: the last entry with a handle counts.
        if (const int i = queue_count.fetch_add(1); i < kQueues) {
            queues[i].doorbell = doorbell;
            queues[i].agent = agent;
            queues[i].queue.store(*queue, std::memory_order_release);
        }
    }
    return status;
}

// HIP reserves its packets with this call alone, on the thread that then writes them and rings once. The card runs a few queues at a time and
// reads the write index of one it brings back, without a doorbell. So the index counts the packets only when they are complete.
std::uint64_t on_reserve(const hsa_queue_t* queue, std::uint64_t packets) {
    for (int i = std::min(queue_count.load(std::memory_order_acquire), kQueues) - 1; i >= 0 && !held; --i)
        if (queues[i].queue.load(std::memory_order_acquire) == queue) (held = &queues[i])->writing.lock();
    if (!held || held->queue.load(std::memory_order_relaxed) != queue) return add_index(queue, packets);
    return load_index(queue) + std::exchange(unseen, unseen + packets);
}
template<class Store>
void ring(Store store, hsa_signal_t doorbell, hsa_signal_value_t value) {
    const bool own = held && held->doorbell == doorbell.handle;
    if (own) add_index(held->queue.load(std::memory_order_relaxed), std::exchange(unseen, 0));
    store(doorbell, value);
    if (own) std::exchange(held, nullptr)->writing.unlock();
}

// The queue's argument slots, at its first launch with a record or without the barrier. Without them (no resizable BAR, no flush register,
// no room) the arguments stay where HIP put them, which a launch with a record cannot survive: links behind it would wait for blocks nobody
// counts, and one without a link reads behind HIP's arguments (chain.h, no_record).
void open_arguments(Queue& q, const hsa_queue_t& queue) {
    q.tried = true;
    if (const char* e = shifter::host::hip_overrides().host_arguments.get(); e && *e == '1') return;
    hsa_amd_hdp_flush_t flush{};
    if (core_api->hsa_agent_get_info_fn(q.agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_HDP_FLUSH), &flush) != HSA_STATUS_SUCCESS ||
        !flush.HDP_MEM_FLUSH_CNTL) return;
    struct Find { hsa_amd_memory_pool_t pool{}; bool found = false; } vram;
    amd_api->hsa_amd_agent_iterate_memory_pools_fn(q.agent, [](hsa_amd_memory_pool_t pool, void* data) {
        hsa_amd_segment_t segment{}; std::uint32_t flags = 0; bool may = false;
        amd_api->hsa_amd_memory_pool_get_info_fn(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment);
        amd_api->hsa_amd_memory_pool_get_info_fn(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
        amd_api->hsa_amd_memory_pool_get_info_fn(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &may);
        if (segment != HSA_AMD_SEGMENT_GLOBAL || !may || !(flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED)) return HSA_STATUS_SUCCESS;
        *static_cast<Find*>(data) = {pool, true};
        return HSA_STATUS_INFO_BREAK;
    }, &vram);
    hsa_agent_t cpu{};
    core_api->hsa_iterate_agents_fn([](hsa_agent_t agent, void* data) {
        hsa_device_type_t type{};
        core_api->hsa_agent_get_info_fn(agent, HSA_AGENT_INFO_DEVICE, &type);
        if (type != HSA_DEVICE_TYPE_CPU) return HSA_STATUS_SUCCESS;
        *static_cast<hsa_agent_t*>(data) = agent;
        return HSA_STATUS_INFO_BREAK;
    }, &cpu);
    if (!vram.found || !cpu.handle) return;
    hsa_amd_memory_pool_access_t access = HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED;
    amd_api->hsa_amd_agent_memory_pool_get_info_fn(cpu, vram.pool, HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS, &access);
    if (access == HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED) return;
    void* slots = nullptr;
    if (amd_api->hsa_amd_memory_pool_allocate_fn(vram.pool, std::size_t(queue.size) * kSlot, 0, &slots) != HSA_STATUS_SUCCESS) return;
    if (amd_api->hsa_amd_agents_allow_access_fn(1, &cpu, nullptr, slots) != HSA_STATUS_SUCCESS) {
        amd_api->hsa_amd_memory_pool_free_fn(slots);
        return;
    }
    q.flush = flush.HDP_MEM_FLUSH_CNTL;
    q.arguments = static_cast<std::byte*>(slots);
}

// Argument bytes of a kernel, from its descriptor in the loaded code object's host copy; 0 if unknown.
std::uint32_t argument_bytes(Queue& q, std::uint64_t object) {
    if (const auto it = q.sizes.find(object); it != q.sizes.end()) return it->second;
    static const auto host_address = [] {
        hsa_ven_amd_loader_1_00_pfn_t loader{};
        return core_api->hsa_system_get_major_extension_table_fn(HSA_EXTENSION_AMD_LOADER, 1, sizeof loader, &loader) == HSA_STATUS_SUCCESS
            ? loader.hsa_ven_amd_loader_query_host_address : nullptr;
    }();
    const void* descriptor = nullptr;
    std::uint32_t bytes = 0;
    if (host_address && host_address(reinterpret_cast<const void*>(object), &descriptor) == HSA_STATUS_SUCCESS && descriptor)
        std::memcpy(&bytes, static_cast<const std::byte*>(descriptor) + 8, sizeof bytes);       // kernel_descriptor_t::kernarg_size
    return q.sizes[object] = bytes;
}

void prepare(hsa_signal_t doorbell, hsa_signal_value_t index) {
    for (int i = std::min(queue_count.load(std::memory_order_acquire), kQueues) - 1; i >= 0; --i) {
        const auto* queue = queues[i].queue.load(std::memory_order_acquire);
        if (!queue || queues[i].doorbell != doorbell.handle) continue;
        auto& q = queues[i];
        const auto slot = std::uint64_t(index) & (queue->size - 1);
        auto& packet = static_cast<hsa_kernel_dispatch_packet_t*>(queue->base_address)[slot];
        const auto old = __atomic_load_n(&packet.header, __ATOMIC_RELAXED);
        if ((old & 0xffu) != HSA_PACKET_TYPE_KERNEL_DISPATCH) return;
        // The launch's own packet, and no other: on the way to it HIP also writes completion signals and may put a barrier packet in front.
        const bool acquires = own_acquire, recorded = has_record;
        own_acquire = has_record = false;
        if ((acquires || recorded) && !q.tried) open_arguments(q, *queue);
        if (recorded && !q.arguments) {
            std::fprintf(stderr, "chained launch: no argument slots in the card's memory; run without the narrow pass\n");
            std::abort();
        }
        if (q.arguments && packet.kernarg_address) {
            if (const auto bytes = argument_bytes(q, packet.kernel_object); bytes && bytes <= kSlot) {
                std::memcpy(q.arguments + slot * kSlot, packet.kernarg_address, bytes);
                if (recorded && bytes <= kRecordAt) std::memcpy(q.arguments + slot * kSlot + kRecordAt, record, sizeof record);
                else std::memset(q.arguments + slot * kSlot + kRecordAt, 0, sizeof record);
                // The flush is a posted write; the read is answered only behind it, so the arguments are there before the packet names them.
                _mm_sfence();
                *q.flush = 1;
                (void)*q.flush;
                __atomic_store_n(&packet.kernarg_address, static_cast<void*>(q.arguments + slot * kSlot), __ATOMIC_RELEASE);
            }
        }
        constexpr unsigned kFields = (1u << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) - 1;       // the type and the barrier bit
        if (acquires && !(old >> HSA_PACKET_HEADER_BARRIER & 1u))
            __atomic_store_n(&packet.header, std::uint16_t((old & kFields) | HSA_FENCE_SCOPE_NONE << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE |
                                                   HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE), __ATOMIC_RELEASE);
        return;
    }
}

std::atomic<bool> any_arguments{false};
void on_release(hsa_signal_t signal, hsa_signal_value_t value) {
    if (own_acquire || has_record) any_arguments.store(true, std::memory_order_relaxed);
    if (any_arguments.load(std::memory_order_relaxed)) prepare(signal, value);
    ring(store_release, signal, value);
}
void on_relaxed(hsa_signal_t signal, hsa_signal_value_t value) {
    if (own_acquire || has_record) any_arguments.store(true, std::memory_order_relaxed);
    if (any_arguments.load(std::memory_order_relaxed)) prepare(signal, value);
    ring(store_relaxed, signal, value);
}

// Before the first HIP call of the process, which starts the HSA runtime.
const bool announced = [] {
    Dl_info self{};
    if (!dladdr(reinterpret_cast<const void*>(&on_create), &self) || !self.dli_fname) return false;
    std::string tools = self.dli_fname;
    if (const char* others = shifter::host::hip_overrides().hsa_tools.get(); others && *others) tools = std::string(others) + " " + tools;
    return setenv("HSA_TOOLS_LIB", tools.c_str(), 1) == 0;
}();

} // namespace

void acquires_itself(bool on) { own_acquire = on; }
void next_record(const void* bytes) { std::memcpy(record, bytes, sizeof record); has_record = true; }
bool fences_installed() { return announced && installed.load(); }
bool records_supported() { return true; }

void install_fences(HsaApiTable* table) {
    auto& core = *table->core_;
    core_api = table->core_;
    amd_api = table->amd_ext_;
    create_queue = core.hsa_queue_create_fn;
    add_index = core.hsa_queue_add_write_index_screlease_fn;
    load_index = core.hsa_queue_load_write_index_relaxed_fn;
    store_release = core.hsa_signal_store_screlease_fn;
    store_relaxed = core.hsa_signal_store_relaxed_fn;
    core.hsa_queue_create_fn = on_create;
    core.hsa_queue_add_write_index_screlease_fn = on_reserve;
    core.hsa_signal_store_screlease_fn = on_release;
    core.hsa_signal_store_relaxed_fn = on_relaxed;
    installed = true;
}

} // namespace shifter_native::pdl::chain

extern "C" __attribute__((visibility("default"))) bool OnLoad(HsaApiTable* table, std::uint64_t, std::uint64_t, const char* const*) {
    shifter_native::pdl::chain::install_fences(table);
    return true;
}
extern "C" __attribute__((visibility("default"))) void OnUnload() {}
