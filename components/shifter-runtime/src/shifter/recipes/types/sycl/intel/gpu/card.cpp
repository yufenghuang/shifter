// The cards of the platform, their memory and the kernels by name.
#include "work.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>

namespace shifter_sycl::gpu {
namespace syclex = sycl::ext::oneapi::experimental;
namespace {

constexpr std::uint32_t kIntel = 0x8086;

std::uint64_t host_memory(const char* key) {                        // bytes, of /proc/meminfo
    std::ifstream file("/proc/meminfo");
    std::string name, rest;
    std::uint64_t kib = 0;
    while (file >> name >> kib) {
        std::getline(file, rest);
        if (name == key) return kib * 1024;
    }
    return 0;
}

std::unique_ptr<Card> describe(const sycl::device& device, const sycl::context& context) {
    auto card = std::make_unique<Card>();
    card->native->device = device;
    card->native->context = context;
    if (device.has(sycl::aspect::ext_intel_device_info_uuid)) {
        const auto uuid = device.get_info<sycl::ext::intel::info::device::uuid>();
        std::copy(uuid.begin(), uuid.end(), card->uuid.begin());
    }
    if (device.has(sycl::aspect::ext_intel_device_id)) card->device_id = device.get_info<sycl::ext::intel::info::device::device_id>();
    card->name = device.get_info<sycl::info::device::name>() + " [SYCL]";
    if (device.has(sycl::aspect::ext_intel_pci_address)) {
        const auto address = device.get_info<sycl::ext::intel::info::device::pci_address>();
        auto& pci = card->pci;
        if (std::sscanf(address.c_str(), "%x:%x:%x.%x", &pci[0], &pci[1], &pci[2], &pci[3]) != 4) pci = {};
    }
    card->vram = device.get_info<sycl::info::device::global_mem_size>();
    card->discrete = !device.get_info<sycl::info::device::host_unified_memory>();
    card->local_bytes = std::uint32_t(std::min<std::uint64_t>(device.get_info<sycl::info::device::local_mem_size>(), 49152));
    card->group_size = std::uint32_t(std::min<std::size_t>(device.get_info<sycl::info::device::max_work_group_size>(), 1024));
    if (device.has(sycl::aspect::ext_intel_matrix))
        for (const auto& shape : device.get_info<syclex::info::device::matrix_combinations>())
            card->matrix |= shape.atype == syclex::matrix::matrix_type::sint8 && (shape.nsize == 16 || shape.max_nsize == 16);
    card->system = host_memory("MemTotal:") / 4 * 3;
    return card;
}

bool runs_kernels(const sycl::device& device) {                     // they need sub-groups of 16 or 32
    if (device.get_info<sycl::info::device::vendor_id>() != kIntel) return false;
    const auto sizes = device.get_info<sycl::info::device::sub_group_sizes>();
    return std::any_of(sizes.begin(), sizes.end(), [](std::size_t size) { return size >= 16 && size <= 32; });
}

std::vector<std::unique_ptr<Card>> open_cards() {
    setenv("UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS", "1", 0);       // allocations of 4 GiB and more
    setenv("ZES_ENABLE_SYSMAN", "1", 0);                            // the free memory of the card
    // The platform of the default selector with all of its cards; ONEAPI_DEVICE_SELECTOR narrows them.
    const sycl::device preferred(sycl::gpu_selector_v);
    const auto platform = preferred.get_platform();
    auto devices = platform.get_devices(sycl::info::device_type::gpu);
    std::stable_partition(devices.begin(), devices.end(), [&](const auto& device) { return device == preferred; });
    std::vector<std::unique_ptr<Card>> cards;
    // The platform's default context: the native prefill opens its queue in it and reads the same allocations.
    for (const auto& device : devices)
        if (runs_kernels(device)) cards.push_back(describe(device, platform.ext_oneapi_get_default_context()));
    if (cards.empty()) throw std::runtime_error("the SYCL platform has no Intel GPU");
    return cards;
}

}  // namespace

Card::Card() : native(std::make_unique<Native>()) {}
Card::~Card() = default;

const std::vector<std::unique_ptr<Card>>& cards() {
    static const auto opened = open_cards();
    return opened;
}

Budget device_budget(const Card& card) {
    const std::uint64_t used = card.native->device_bytes;
    std::uint64_t free = card.vram > used ? card.vram - used : 0;
    if (card.native->device.has(sycl::aspect::ext_intel_free_memory)) {
        try { free = card.native->device.get_info<sycl::ext::intel::info::device::free_memory>(); } catch (const sycl::exception&) {}
    }
    return {std::min(card.vram, used + free), used};
}

KernelRef kernel(const std::string& name, const std::string& family, bool own) {
    static std::mutex mutex;
    static std::map<std::tuple<std::string, std::string, bool>, KernelEntry> entries;
    const std::lock_guard lock(mutex);
    const auto [found, added] = entries.try_emplace({name, family, own});
    auto& entry = found->second;
    if (!added) return &entry;
    entry.label = family.empty() || family == name ? name : name + "/" + family;
    if (const auto* bindings = own ? bindings_of(name) : nullptr) entry.bindings = *bindings;
    const auto registered = [](const std::string& key) {
        const auto at = registry().find(key);
        return at == registry().end() ? nullptr : at->second;
    };
    for (const auto* key : {&name, &family}) {
        if (key->empty()) continue;
        entry.kernel = registered(*key);
        entry.lanes = registered(*key + "_lanes");
        if (entry.kernel || entry.lanes) break;
    }
    return &entry;
}
const std::string& name_of(KernelRef kernel) { return kernel->label; }

std::byte* Gpu::allocate(std::uint64_t bytes, bool host) {
    auto& card = *card_.native;
    // 64 KiB behind the end: kernels read a few bytes past a buffer (the word behind the last field of a packed row), and a page fault there loses the
    // card. They do not count as used.
    const std::size_t size = std::max<std::size_t>(bytes, 64) + 65536;
    void* pointer = nullptr;
    try {
        pointer = host ? sycl::aligned_alloc_host(4096, size, card.context) : sycl::aligned_alloc_device(4096, size, card.device, card.context);
    } catch (const sycl::exception&) { return nullptr; }
    if (pointer) (host ? card.host_bytes : card.device_bytes) += bytes;
    return static_cast<std::byte*>(pointer);
}

void Gpu::free(std::byte* pointer, std::uint64_t bytes, bool host) noexcept {
    if (!pointer) return;
    auto& card = *card_.native;
    (host ? card.host_bytes : card.device_bytes) -= bytes;
    try {
        const std::lock_guard lock(native_->compute.mutex);
        if (native_->live) native_->live->freeing(pointer, bytes);  // a reader of weights may still run behind a pass
        native_->banks.remove(pointer, bytes);
        sycl::free(pointer, card.context);
    } catch (const std::exception& error) {                         // the card may still read it
        std::fprintf(stderr, "shifter: %llu bytes of the GPU are kept, a lane of the chain failed: %s\n", (unsigned long long)bytes, error.what());
    }
}

void Gpu::lane_bank(std::byte* at, std::uint64_t bytes) { native_->banks.add(at, bytes); }
void Gpu::lane_slots(std::byte* at, std::uint64_t bytes, std::uint32_t bits, std::uint32_t columns, const std::byte* book) {
    native_->banks.add_slots(at, bytes, {bits, columns}, book);
}

}  // namespace shifter_sycl::gpu
