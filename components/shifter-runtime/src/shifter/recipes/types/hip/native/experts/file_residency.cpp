#include "hip/hip_runtime.h"
#include "shifter/recipes/types/hip/native/experts/bank.h"
#include "shifter/recipes/types/hip/native/experts/residency.h"
#include "shifter/recipes/types/hip/native/core/file_expert_slots.h"

namespace shifter_native::cuda_experts {

namespace {

template<class Stats>
void read_operand(const BankField& field, const io::ReadOnlyFile& file, std::size_t offset,
                  std::span<std::byte> output, PinnedHostBuffer& scratch, Stats& stats) {
    field.file_source.read(offset, output, [&](std::size_t pos, std::span<std::byte> bytes) {
        file_cache::read_file_range(file,pos,bytes,scratch,stats);
    });
}

}  // namespace

struct ExpertResidency::FileRamCache : file_cache::FileReadCache<FileStats> {
    using FileReadCache::FileReadCache;
};

ExpertResidency::ExpertResidency(Device device, int draft_tier, DiagnosticSink diagnostics)
    : draft_tier_(draft_tier), device_(device), diagnostics_(std::move(diagnostics)) {}

void ExpertResidency::register_layer(int layer, Bank& bank, bool file) {
    if (file && file_layers_.size() <= std::size_t(layer)) file_layers_.resize(std::size_t(layer) + 1);
    for (auto& [field, storage] : bank.fields) {
        if (storage.tiered) tiered_.push_back({&storage.tiered, layer});
        if (storage.file_device.slots()) file_layers_[layer].push_back({bank.row_file.get(), &storage});
    }
}

void ExpertResidency::prepare_file_storage(bool direct) {
    if (!experts_file_backed()) return;
    prepare_file_experts();
    if (direct) {
        file_slots_.direct_read_scratch = PinnedHostBuffer(TieredBuffer::kChunk + 4096);
        host_bytes_ += file_slots_.direct_read_scratch.size();
    }
}

ExpertResidency::~ExpertResidency() {
    if (file_slots_.ram) {
        (void)synchronize_device();
        file_slots_.ram.reset();
    }
}

void ExpertResidency::prepare_expert_ram_cache(int budget_mib, bool prefetch) {
    if (budget_mib < 0) throw std::invalid_argument("expert host cache budget must be nonnegative");
    if (budget_mib == 0) return;
    std::size_t stride = 0;
    for (const auto& layer : file_slot_layers_) stride = std::max(stride, layer.file_bytes);
    if (!stride) return;
    const auto budget = std::size_t(budget_mib) << 20;
    const auto fixed = file_staging_.size() + file_slots_.map.size() + file_slots_.routes.size()
        + file_slots_.direct_read_scratch.size() * (prefetch ? 2 : 1);
    if (budget < fixed)
        throw std::invalid_argument("expert host cache budget is smaller than its pinned staging requirement");
    const auto slots = std::min((budget - fixed) / stride, std::size_t(expert_slot_layers_) * expert_slot_count_);
    if (slots) {
        file_slots_.ram = std::make_unique<FileRamCache>(std::size_t(expert_slot_layers_) * expert_slot_count_,
            stride, slots, prefetch, file_slots_.direct_read_scratch.size(),
            [this](int key, std::byte* address, PinnedHostBuffer& bounce, FileStats& stats) {
                load_file_expert(key / expert_slot_count_, key % expert_slot_count_, address, bounce, stats);
            });
        host_bytes_ += file_slots_.ram->pinned_bytes();
    }
    report(diagnostics_, LogLevel::Info, "File experts: %zu pinned RAM slots under %d MiB budget, prefetch %s\n",
                 slots, budget_mib, prefetch && slots ? "enabled" : "disabled");
}

void ExpertResidency::release_file_leases() {
    if (file_slots_.ram) file_slots_.ram->release();
}

void ExpertResidency::load_file_expert(int layer, int expert, std::byte* output, PinnedHostBuffer& scratch,
                                   FileStats& stats) const {
    for (const auto& binding : file_slot_layers_[layer].planes) {
        if (!binding.file) continue;
        const auto stride = expert_slot_planes_[binding.storage].stride;
        read_operand(*binding.field, *binding.file, std::size_t(expert) * stride,
                        {output + binding.cache_offset, stride}, scratch, stats);
    }
}

void ExpertResidency::prepare_file_experts() {
    std::size_t max_chunks = 0;
    for (const auto& layer : file_layers_) {
        std::size_t chunks = 0;
        for (const auto& plane : layer) chunks += plane.field->file_device.slots();
        max_chunks = std::max(max_chunks, chunks);
    }
    if (!max_chunks) return;
    const auto bytes = max_chunks * TieredBuffer::kChunk;
    file_staging_ = PinnedHostBuffer(bytes);
    const RegionScope scope(region_.id());
    file_chunks_ = DeviceChunks(device_, max_chunks);
    device_bytes_ += bytes;
    host_bytes_ += bytes;
    for (const auto& layer : file_layers_) {
        std::size_t slot = 0;
        for (const auto& plane : layer)
            for (std::size_t c = 0; c < plane.field->file_device.slots(); ++c)
                plane.field->file_device.map(c, file_chunks_[slot++]);
    }
}

void ExpertResidency::stage_file_layer(int layer, const std::int32_t* routes, int count, int experts, hipStream_t stream) {
    if (layer < 0 || std::size_t(layer) >= file_layers_.size() || file_layers_[layer].empty()) return;
    const auto cuda_check = [](hipError_t error) {
        if (error != hipSuccess)
            throw std::runtime_error(std::string("expert file staging: ") + hipGetErrorString(error));
    };
    const bool whole_layer = !slots::use_file_expert_slots(count, experts);
    if (!whole_layer && file_expert_slots() && (expert_slot_quota_ || file_slots_.ram) &&
        !file_slot_layers_[layer].planes.empty()) {
        stage_file_slots(layer, routes, count, experts, stream);
        return;
    }
    std::vector<std::int32_t> ids(whole_layer ? 0 : count);
    if (!whole_layer)
        cuda_check(hipMemcpyAsync(ids.data(), routes, ids.size() * sizeof(ids[0]), hipMemcpyDeviceToHost, stream));
    cuda_check(hipStreamSynchronize(stream));  // Releases the shared device and host staging space.
    release_file_leases();
    std::unique_ptr<bool[]> needed(new bool[experts]);
    std::fill_n(needed.get(), experts, whole_layer);
    try {
        slots::mark_needed(ids, std::span(needed.get(), experts));
    } catch (const std::runtime_error&) {
        throw std::runtime_error("invalid file-backed expert route");
    }
    file_slots_.statistics.gpu_misses += std::count(needed.get(), needed.get() + experts, true);
    slots::StagingCursor staging(static_cast<std::byte*>(file_staging_.data()), file_staging_.size());
    for (const auto& plane : file_layers_[layer]) {
        const auto& field = *plane.field;
        if (field.file_bytes % experts) throw std::runtime_error("misaligned file-backed expert plane");
        const auto stride = field.file_bytes / experts;
        auto* destination = static_cast<std::byte*>(field.file_device.data());
        slots::for_each_run(experts, [&](int key) { return needed[key]; }, [&](int first, int last) {
            const auto bytes = std::size_t(last - first) * stride;
            const auto offset = std::size_t(first) * stride;
            auto* host = staging.take(bytes);
            const auto start = std::chrono::steady_clock::now();
            read_operand(field, *plane.file, offset, {host, bytes}, file_slots_.direct_read_scratch, file_slots_.statistics);
            file_slots_.statistics.blocked_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start).count();
            cuda_check(hipMemcpyAsync(destination + offset, host, bytes, hipMemcpyHostToDevice, stream));
        });
    }
}

void ExpertResidency::stage_file_slots(int layer, const std::int32_t* routes, int count, int experts, hipStream_t stream) {
    slots::stage_file_expert_slots(layer, routes, count, experts, stream,
        std::span(file_slot_layers_), expert_slot_quota_, file_slots_.clock,
        {file_slots_.routes, file_slots_.map, expert_slot_map_, file_staging_, file_slots_.direct_read_scratch},
        static_cast<file_cache::FileReadCache<FileStats>*>(file_slots_.ram.get()), file_slots_.statistics,
        [&](const FileSlotPlane& record) {
            const auto& plane = expert_slot_planes_[record.storage];
            return slots::FileExpertPlaneView{record.file, static_cast<const std::byte*>(record.field->data()),
                static_cast<std::byte*>(record.field->file_device.data()),
                static_cast<std::byte*>(plane.data.data()), plane.stride,
                record.cache_offset};
        }, [&](const FileSlotPlane& record, std::size_t offset, std::span<std::byte> bytes,
               PinnedHostBuffer& scratch, FileStats& stats) {
            read_operand(*record.field,*record.file,offset,bytes,scratch,stats);
        });
}

ExpertResidency::FileStats ExpertResidency::file_expert_statistics(bool reset) {
    auto totals = reset ? std::exchange(file_slots_.statistics, {}) : file_slots_.statistics;
    totals.pinned_bytes = file_staging_.size() + file_slots_.map.size() + file_slots_.routes.size() + file_slots_.direct_read_scratch.size();
    if (file_slots_.ram) {
        const auto prefetch = file_slots_.ram->take_prefetch_stats(reset);
        totals.pinned_bytes += file_slots_.ram->pinned_bytes();
        totals.bytes += prefetch.bytes;
        totals.read_bytes += prefetch.read_bytes;
        totals.prefetched_bytes = prefetch.bytes;
    }
    return totals;
}

} // namespace shifter_native::cuda_experts
