#include "shifter/regions/shared/experts/parallel/decode_offload.h"
#include "shifter/regions/shared/experts/parallel/prefill_offload.h"
#include "shifter/recipes/types/cuda/native/experts/bank.h"
#include "shifter/recipes/types/cuda/native/experts/residency.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/file_expert_slots.h"

#include <algorithm>
#include <chrono>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace shifter_native::cuda_experts {
namespace {
// Adaptive expert slots decay reuse by 0.85 per invocation and allow at most 96 promotions per
// layer over the clock window. Trace replay confirmed these settings. Evicting the coldest idle expert instead of the
// next one in rotation takes a third off a drafted round's misses (SQ8 on an RTX 5090: 36 to 23, 402 to 456 tok/s);
// a decay of 0.95 or 0.98 adds nothing to it.
constexpr cuda_slots::SlotPolicy kExpertSlotPolicy{.shared = true};
} // namespace

void ExpertResidency::prepare_cold_cache(std::size_t budget, int experts, bool automatic) {
    if (!budget || tiered_.empty()) return;
    const RegionScope scope(region_.id());
    for (const auto& [buffer, layer] : tiered_) {
        if (std::size_t(layer) >= cold_layer_stride_.size()) cold_layer_stride_.resize(layer + 1);
        cold_layer_stride_[layer] += buffer->size() / experts;
    }
    for (auto size : cold_layer_stride_) cold_rank_stride_ += size;
    const auto rank_cost = cold_rank_stride_ + cold_layer_stride_.size() * sizeof(int);
    cold_slots_ = int(std::min<std::size_t>(budget / rank_cost, experts));
    if (!cold_slots_) return;
    cold_keys_ = DeviceBuffer(device_, cold_layer_stride_.size() * cold_slots_ * sizeof(int));
    cold_cache_ = DemandDeviceBuffer(device_, cold_rank_stride_ * cold_slots_, TieredBuffer::kChunk);
    if (automatic) {
        cold_experts_ = experts;
        cold_control_ = DeviceBuffer(device_, sizeof(int));
        cold_control_.fill(0);
        cold_seen_ = DeviceBuffer(device_, cold_layer_stride_.size() * experts * sizeof(int));
        cold_stats_ = DeviceBuffer(device_, 2 * sizeof(unsigned long long));
        cold_seen_.fill(0);
        cold_stats_.fill(0);
    } else {
        cold_quota_ = cold_slots_;
        cold_cache_.ensure(cold_cache_.size(), nullptr);
    }
    cold_keys_.fill(0xff);
    device_bytes_ += cold_cache_.committed_bytes() + cold_keys_.size();
}

std::array<unsigned long long, 2> ExpertResidency::cold_cache_observation() {
    std::array<unsigned long long, 2> totals{};
    if (cold_cache_auto()) {
        cold_stats_.copy_to_host(totals.data(), sizeof(totals));
        cold_stats_.fill(0);
        cold_seen_.fill(0);
    }
    return totals;
}

void ExpertResidency::resize_cold_cache(int slots, cudaStream_t stream) {
    if (!cold_cache_auto() || slots < 0 || slots > cold_slots_) throw std::invalid_argument("invalid expert cache quota");
    if (slots == cold_quota_) return;
    const auto before = cold_cache_.committed_bytes();
    const auto bytes = cold_rank_stride_ * slots;
    cold_cache_.ensure(bytes, stream);
    cold_cache_.trim(bytes);
    device_bytes_ = device_bytes_ - before + cold_cache_.committed_bytes();
    cold_quota_ = slots;
    cold_keys_.fill(0xff);
    cold_control_.copy_from_host(&cold_quota_, sizeof(cold_quota_));
}

void ExpertResidency::lend_cold_cache() {
    if (!cold_cache_enabled()) return;
    const auto bytes = cold_cache_.committed_bytes();
    cold_cache_.clear();
    if (cold_cache_auto()) cold_control_.fill(0);
    device_bytes_ -= bytes;
}

void ExpertResidency::restore_cold_cache(cudaStream_t stream) {
    if (!cold_quota_ || cold_cache_enabled()) return;
    cold_cache_.ensure(cold_cache_bytes(), stream);
    cold_keys_.fill(0xff);
    if (cold_cache_auto()) cold_control_.copy_from_host(&cold_quota_, sizeof(cold_quota_));
    device_bytes_ += cold_cache_.committed_bytes();
}

// The CPU path answers a miss from RAM, but its swaps and staged experts go through one slot of every layer.
int ExpertResidency::least_slots() const {
    return (host_policy_configured_ || host_policy_expected_) && direct_expert_slots() && !file_expert_slots() ? 1 : 0;
}

std::size_t ExpertResidency::staging_floor() const {
    const int least = least_slots();
    return wide_staging_floor() + (least ? slot_bytes(least) - slot_bytes(0) : 0);
}

std::size_t ExpertResidency::wide_staging_floor() const {
    std::vector<std::size_t> chunks;
    for (const auto& [buffer, layer] : tiered_) {
        if (std::size_t(layer) >= chunks.size()) chunks.resize(layer + 1, 0);
        chunks[layer] += buffer->chunks();
    }
    std::array<std::size_t, 3> largest{};
    for (std::size_t l = 0; l < chunks.size(); ++l) {
        auto& size = largest[stage_pool(int(l))];
        size = std::max(size, chunks[l]);
    }
    return (largest[0] + largest[1] + largest[2]) * TieredBuffer::kChunk;
}

std::size_t ExpertResidency::tiered_bytes() const {
    std::size_t total = 0;
    for (const auto& plane : tiered_) total += plane.buffer->chunks() * TieredBuffer::kChunk;
    return total;
}

std::size_t ExpertResidency::place_experts(std::size_t budget, const std::vector<double>* heat, int experts) {
    if (direct_expert_slots()) return resize_expert_slots(budget);
    // Score every chunk by the heat of the experts it holds (bytes-weighted), hottest first.
    struct Candidate { double score; std::size_t plane, chunk; };
    std::vector<Candidate> order;
    int layers = 0;
    for (std::size_t p = 0; p < tiered_.size(); ++p) {
        const auto& [buffer, layer] = tiered_[p];
        layers = std::max(layers, layer + 1);
        for (std::size_t c = 0; c < buffer->chunks(); ++c) {
            const double score = heat ? chunk_score(p, c, *heat, experts) : -double(layer) - double(c) / buffer->chunks();
            order.push_back({score, p, c});
        }
    }
    std::stable_sort(order.begin(), order.end(), [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
    // The staging pools hold the most host chunks of any even and any odd layer: take the largest
    // resident set whose chunks and pools fit the budget.
    const auto pools_for = [&](std::size_t resident) {
        std::vector<std::size_t> host(layers, 0);
        for (std::size_t i = resident; i < order.size(); ++i) ++host[tiered_[order[i].plane].layer];
        std::array<std::size_t, 3> largest{1, 1, draft_tier_ >= 0 ? 1u : 0u};
        for (int l = 0; l < layers; ++l) {
            auto& size = largest[stage_pool(l)];
            size = std::max(size, host[l]);
        }
        return largest[0] + largest[1] + largest[2];
    };
    const std::size_t slots = budget / TieredBuffer::kChunk;
    std::size_t resident = std::min(slots, order.size());
    while (resident && resident + pools_for(resident) > slots) {
        const std::size_t over = resident + pools_for(resident) - slots;
        resident -= std::min(resident, std::max<std::size_t>(1, over / 2));
    }
    // Free the staging memory first (staged chunks map their host memory again), then demote,
    // then promote, so the device never holds more than the budget.
    if (const auto error = synchronize_device(); error != cudaSuccess)
        throw std::runtime_error(std::string("expert placement ordering: ") + cudaGetErrorString(error));
    for (const auto& plane : tiered_)
        for (std::size_t c = 0; c < plane.buffer->chunks(); ++c) plane.buffer->unstage(c);
    for (auto& window : pool_windows_) window.clear();
    for (auto& window : source_windows_) window.clear();
    pools_ = {};
    for (std::size_t i = resident; i < order.size(); ++i) tiered_[order[i].plane].buffer->place(order[i].chunk, false);
    resize::point("moved");
    std::size_t placed = 0;
    for (std::size_t i = 0; i < resident; ++i) {
        if (!tiered_[order[i].plane].buffer->place(order[i].chunk, true)) break;
        placed += TieredBuffer::kChunk;
    }
    stage(experts);
    return placed + staging_bytes();
}

void ExpertResidency::prepare_expert_slots(std::span<const std::array<Bank*, 2>> banks, int experts, bool adaptive, int paths) {
    const RegionScope scope(region_.id());
    if (paths < 1 || paths > experts) throw std::invalid_argument("a token uses between one expert and all of them");
    paths_ = paths;
    const int layers = int(banks.size());
    const bool file = experts_file_backed();
    if (pooled()) {
        if (file || draft_experts_tiered() || experts < 1 || experts > cuda_slots::kMaxSlotExperts) throw std::invalid_argument("the RAM-limited expert store needs resident-MTP, RAM-backed experts");
        expert_slot_count_ = experts;   // the pointer tables are sized by it
        pool_ptrs_ = PinnedHostBuffer(std::size_t(layers) * kMaxStagePlanes * experts * sizeof(void*));
        std::fill_n(static_cast<const unsigned char**>(pool_ptrs_.data()), layers * kMaxStagePlanes * experts, nullptr);
        cpu_ptrs_.assign(std::size_t(layers) * kMaxStagePlanes * experts, nullptr);
        pool_layers_.assign(layers, {});
        operand_gid_.assign(layers, {-1, -1, -1, -1, -1, -1});
        host_bytes_ += pool_ptrs_.size();
    }
    if ((!experts_tiered() && !file) || draft_experts_tiered() || experts < 1 || experts > cuda_slots::kMaxSlotExperts) return;
    if (file) file_slot_layers_.resize(layers);
    std::map<const TieredBuffer*, int> staging_plane;
    std::vector<int> plane_index(layers);
    for (const auto& item : tiered_)
        staging_plane.emplace(item.buffer, plane_index.at(item.layer)++);

    std::vector<ExpertSlotLayer> tables(layers);
    expert_slot_eligible_.assign(layers, false);
    std::vector<ops::PackedExpertSlots> views(2 * layers);
    std::vector<std::pair<Bank*, int>> bindings;
    const auto add_operand = [&](ExpertSlotLayer& table, Bank& bank, BankField& field, int layer) {
        const auto stride = field.bytes() / experts;
        if (!stride || stride % 16 || field.bytes() % experts || table.plane_count == kExpertSlotPlanes)
            throw std::invalid_argument("misaligned expert slot operand");
        const int index = field.tiered ? staging_plane.at(&field.tiered) : -1;
        const auto* source = field.tiered ? field.tiered.host_view() : field.data();   // null for a pooled plane (host_of serves)
        int row_bytes = 0, tile_bytes = 0;
        if (bank.tile_columns) {    // the loader tiles the file's bytes the way prepare_experts tiles a resident plane
            const bool groups = bank.fields.contains("r") && &field == &bank.fields.at("r");
            row_bytes = groups ? bank.width / 16 : int(ops::code_bytes(bank.encoding, bank.width));
            tile_bytes = groups ? bank.tile_columns / 16 : int(ops::code_bytes(bank.encoding, bank.tile_columns));
        }
        const int gid = pooled() && field.tiered
            ? register_pool_plane(layer, field, experts, long(stride), table.plane_count, row_bytes, tile_bytes, bank.rows / experts) : -1;
        // Bulk code planes use large mappings; small row metadata stays at the
        // device's minimum granularity to avoid reserving one large page per layer.
        const std::size_t page = stride >= TieredBuffer::kChunk / 64 ? TieredBuffer::kChunk : 0;
        if (file) {
            auto& cache = file_slot_layers_[layer];
            cache.planes.push_back({field.file_bytes ? bank.row_file.get() : nullptr, &field,
                                    expert_slot_planes_.size(), cache.file_bytes});
            if (field.file_bytes) cache.file_bytes += stride;
        }
        auto& storage = expert_slot_planes_.emplace_back(SlotPlaneStorage{
            DemandDeviceBuffer(device_, stride * experts, page), stride, layer});
        ExpertSlotPlane operand{static_cast<const unsigned char*>(source),
            static_cast<unsigned char*>(storage.data.data()), static_cast<long long>(stride), index};
        if (gid >= 0) operand.host_of = pool_table(gid);
        table.planes[table.plane_count++] = operand;
        return operand;
    };
    for (int layer = 0; layer < layers; ++layer) {
        if (!banks[layer][0] || !banks[layer][1]) continue;     // another stage's layer: no slots, no pooled planes
        auto& gate = *banks[layer][0];
        auto& down = *banks[layer][1];
        const auto eligible = [experts, file](const Bank& bank) {
            return bank.packed && !bank.host_resident && bool(bank.row_file) == file && !bank.joined_codes &&
                bank.shape.size() == 3 && bank.shape[0] == experts &&
                bank.rows % experts == 0 && (!bank.tile_columns || (bank.rows / experts) % 16 == 0);
        };
        if (!eligible(gate) || !eligible(down)) {
            if (pooled()) throw std::invalid_argument("layer " + std::to_string(layer) + " cannot use the RAM-limited expert store");
            continue;
        }
        expert_slot_eligible_[layer] = true;
        for (int side = 0; side < 2; ++side) {
            auto& bank = side ? down : gate;
            const auto code_field = ops::codebook_encoding(bank.encoding) ? "fields" : "q";
            auto& table = tables[layer];
            const auto codes = add_operand(table, bank, bank.fields.at(code_field), layer);
            const auto groups = bank.fields.contains("r")
                ? add_operand(table, bank, bank.fields.at("r"), layer) : ExpertSlotPlane{};
            // A block format keeps its scales among the codes and has no plane of them.
            const auto scales = bank.fields.contains("co")
                ? add_operand(table, bank, bank.fields.at("co"), layer) : ExpertSlotPlane{};
            const int idx = 2 * layer + side;
            views[idx] = {nullptr, codes.slots, groups.slots, scales.slots,
                          codes.stride, groups.stride, scales.stride};
            bindings.emplace_back(&bank, idx);
        }
        std::size_t ram_bytes = 0, extra_device_bytes = 0;
        for (int plane = 0; plane < tables[layer].plane_count; ++plane) {
            const auto& operand = tables[layer].planes[plane];
            (operand.stage_plane < 0 ? extra_device_bytes : ram_bytes) += operand.stride;
        }
        if (ram_bytes) tables[layer].promotion_cost = float(extra_device_bytes) / ram_bytes;
        tables[layer].policy = kExpertSlotPolicy;
    }
    if (bindings.empty()) {
        file_slot_layers_.clear();
        return;
    }
    // The wide path uses two existing staging pools. The slot pool replaces the
    // permanent expert chunks, and both allocations count against one budget.
    const auto keys = std::size_t(experts) * layers;
    expert_slot_map_ = DeviceBuffer(device_, keys * sizeof(int));
    expert_slot_map_.fill(0xff);
    expert_slot_layers_ = layers;
    expert_slot_count_ = experts;
    if (file) {
        file_slots_.routes = PinnedHostBuffer(2 * experts * sizeof(int));
        file_slots_.map = PinnedHostBuffer(keys * sizeof(int));
        std::fill_n(static_cast<int*>(file_slots_.map.data()), keys, -1);
        for (int layer = 0; layer < layers; ++layer) {
            auto& cache = file_slot_layers_[layer];
            if (cache.planes.empty()) continue;
            cache.owners.assign(experts, -1);
            cache.last_used.resize(experts);
            views[2 * layer].slots = views[2 * layer + 1].slots =
                static_cast<int*>(expert_slot_map_.data()) + layer * experts;
        }
        expert_slot_banks_ = DeviceBuffer(device_, views.size() * sizeof(ops::PackedExpertSlots));
        expert_slot_banks_.copy_from_host(views.data(), expert_slot_banks_.size());
        for (const auto& [bank, idx] : bindings)
            bank->slots = static_cast<const ops::PackedExpertSlots*>(expert_slot_banks_.data()) + idx;
        device_bytes_ += expert_slot_map_.size() + expert_slot_banks_.size();
        host_bytes_ += file_slots_.routes.size() + file_slots_.map.size();
        return;
    }
    if (pooled()) finish_pool(layers, experts);
    expert_slot_reverse_ = DeviceBuffer(device_, keys * sizeof(int));
    expert_slot_stamps_ = DeviceBuffer(device_, keys * sizeof(unsigned));
    expert_slot_clock_ = DeviceBuffer(device_, layers * 3 * sizeof(unsigned));
    expert_slot_heat_ = DeviceBuffer(device_, keys * sizeof(float));
    expert_slot_heat_epochs_ = DeviceBuffer(device_, keys * sizeof(unsigned));
    expert_slot_jobs_ = DeviceBuffer(device_, layers * (2 * experts + 1) * sizeof(int));
    expert_slot_stats_ = DeviceBuffer(device_, 9 * sizeof(unsigned long long));
    expert_slot_quota_device_ = DeviceBuffer(device_, (3 * layers + 1) * sizeof(int));   // in force, own, with the staging area; whether it is lent
    slot_quotas_.assign(layers, 0);
    expert_slot_reverse_.fill(0xff);
    expert_slot_stamps_.fill(0);
    expert_slot_clock_.fill(0);
    expert_slot_heat_.fill(0);
    expert_slot_heat_epochs_.fill(0);
    expert_slot_stats_.fill(0);
    expert_slot_quota_device_.fill(0);
    for (int layer = 0; layer < layers; ++layer) {
        auto& table = tables[layer];
        table.slot_of_expert = static_cast<int*>(expert_slot_map_.data()) + layer * experts;
        table.expert_of_slot = static_cast<int*>(expert_slot_reverse_.data()) + layer * experts;
        table.stamp = static_cast<unsigned*>(expert_slot_stamps_.data()) + layer * experts;
        table.clock = static_cast<unsigned*>(expert_slot_clock_.data()) + 3 * layer;
        table.heat = static_cast<float*>(expert_slot_heat_.data()) + layer * experts;
        table.heat_epoch = static_cast<unsigned*>(expert_slot_heat_epochs_.data()) + layer * experts;
        table.quota = static_cast<const int*>(expert_slot_quota_device_.data()) + layer;
        table.staging_lent = static_cast<const int*>(expert_slot_quota_device_.data()) + 3 * layers;
        table.jobs = static_cast<int*>(expert_slot_jobs_.data()) + layer * (2 * experts + 1);
        table.stats = static_cast<unsigned long long*>(expert_slot_stats_.data());
        views[2 * layer].slots = views[2 * layer + 1].slots = table.slot_of_expert;
    }
    expert_slot_tables_ = tables;
    expert_slots_ = DeviceBuffer(device_, tables.size() * sizeof(ExpertSlotLayer));
    expert_slots_.copy_from_host(tables.data(), expert_slots_.size());
    expert_slot_banks_ = DeviceBuffer(device_, views.size() * sizeof(ops::PackedExpertSlots));
    expert_slot_banks_.copy_from_host(views.data(), expert_slot_banks_.size());
    for (const auto& [bank, idx] : bindings)
        bank->slots = static_cast<const ops::PackedExpertSlots*>(expert_slot_banks_.data()) + idx;
    adaptive_slots_ = adaptive;
    device_bytes_ += expert_slots_.size() + expert_slot_banks_.size() + expert_slot_map_.size()
        + expert_slot_reverse_.size() + expert_slot_stamps_.size() + expert_slot_clock_.size()
        + expert_slot_jobs_.size() + expert_slot_stats_.size() + expert_slot_quota_device_.size()
        + expert_slot_heat_.size() + expert_slot_heat_epochs_.size();
}

void ExpertResidency::seed_expert_slots(const std::vector<double>& heat, cudaStream_t stream) {
    if (!direct_expert_slots() || !expert_slot_quota_) return;
    CUDA_CHECK(synchronize_device());
    unmap_shared_slots();
    const auto keys = std::size_t(expert_slot_layers_) * expert_slot_count_;
    std::vector<int> forward(keys, -1), reverse(keys, -1);
    std::vector<int> order(expert_slot_count_);
    for (int layer = 0; layer < expert_slot_layers_; ++layer) {
        if (!expert_slot_eligible_[layer]) continue;
        const int base = layer * expert_slot_count_;
        std::iota(order.begin(), order.end(), 0);
        if (heat.size() == keys)
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return heat[base + a] > heat[base + b]; });
        for (int slot = 0; slot < slot_quotas_[layer]; ++slot) {
            reverse[base + slot] = order[slot];
            forward[base + order[slot]] = slot;
        }
    }
    replay_seed_ = reverse;
    replay_quota_ = expert_slot_quota_;
    replay_quotas_ = slot_quotas_;
    const int widest = *std::max_element(slot_quotas_.begin(), slot_quotas_.end());
    expert_slot_reverse_.copy_from_host(reverse.data(), expert_slot_reverse_.size());
    expert_slot_map_.copy_from_host(forward.data(), expert_slot_map_.size());
    auto from_file = collect_unseeded(reverse);
    CUDA_CHECK(seed_slot_layers(expert_slots(), stage_tables(), expert_slot_layers_, widest, stream));
    if (pooled()) pool_flush(from_file, stream);
    map_shared_slots();
}

// Restore the warm placement for paired eager replays. The seed kernel skips
// negative keys, so unchanged GPU slots never have to cross PCIe again.
void ExpertResidency::restore_expert_seed(cudaStream_t stream) {
    if (!seed_current())
        throw std::logic_error("expert replay requires a fixed seeded slot quota");
    CUDA_CHECK(synchronize_device());
    set_slot_quotas(replay_quotas_);
    std::vector<int> dirty(replay_seed_.size()), forward(replay_seed_.size(), -1);
    expert_slot_reverse_.copy_to_host(dirty.data(), expert_slot_reverse_.size());
    for (std::size_t i = 0; i < dirty.size(); ++i) {
        const auto key = replay_seed_[i];
        if (key >= 0) forward[i - i % expert_slot_count_ + key] = int(i % expert_slot_count_);
        dirty[i] = dirty[i] == key ? -1 : key;
    }
    expert_slot_stamps_.fill(0);
    expert_slot_clock_.fill(0);
    expert_slot_heat_.fill(0);
    expert_slot_heat_epochs_.fill(0);
    expert_slot_stats_.fill(0);
    dma_stage_bytes_ = 0;
    expert_slot_map_.copy_from_host(forward.data(), expert_slot_map_.size());
    expert_slot_reverse_.copy_from_host(dirty.data(), expert_slot_reverse_.size());
    CUDA_CHECK(synchronize_device());
    auto from_file = collect_unseeded(dirty);
    CUDA_CHECK(seed_slot_layers(expert_slots(), stage_tables(), expert_slot_layers_,
                                *std::max_element(slot_quotas_.begin(), slot_quotas_.end()), stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (pooled()) pool_flush(from_file, stream);
    expert_slot_reverse_.copy_from_host(replay_seed_.data(), expert_slot_reverse_.size());
    CUDA_CHECK(synchronize_device());
}

// The bytes `quota` slots per layer map, with the wide staging area.
std::size_t ExpertResidency::slot_bytes(int quota) const {
    std::size_t bytes = file_expert_slots() ? 0 : compact_decode() ? compact_wide_staging_ : staging_bytes();
    for (const auto& plane : expert_slot_planes_) bytes += plane.data.mapped_bytes_for(quota * plane.stride);
    return bytes;
}

int ExpertResidency::slot_quota_within(std::size_t budget) const {
    int lo = 0, hi = expert_slot_count_;
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (slot_bytes(mid) <= budget) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

std::size_t ExpertResidency::resize_expert_slots(std::size_t budget) {
    const bool file = file_expert_slots();
    if (!file && !stage_tables_.size()) stage(expert_slot_count_);
    const int lo = std::max(slot_quota_within(budget), least_slots());
    const auto held = [&] { return file ? slot_bytes(expert_slot_quota_) : slot_bytes(0) + layout_bytes(slot_quotas_); };
    if (lo == expert_slot_quota_) return held();
    CUDA_CHECK(synchronize_device());
    if (host_driver_.filled()) {
        // The policy gave every layer its own number of slots. Return to the uniform layout this resize works on; the
        // next step boundary ranks the experts again within the new size.
        begin_host_policy(nullptr);
    }
    if (file) {
        if (lo < expert_slot_quota_) {
            auto* forward = static_cast<int*>(file_slots_.map.data());
            for (int layer = 0; layer < expert_slot_layers_; ++layer) {
                auto& cache = file_slot_layers_[layer];
                if (cache.planes.empty()) continue;
                for (int slot = lo; slot < expert_slot_quota_; ++slot) {
                    const int key = std::exchange(cache.owners[slot], -1);
                    if (key >= 0) forward[layer * expert_slot_count_ + key] = -1;
                }
            }
            expert_slot_map_.copy_from_host(forward, expert_slot_map_.size());
        }
        for (auto& plane : expert_slot_planes_) {
            plane.data.ensure(lo * plane.stride, nullptr);
            plane.data.trim(lo * plane.stride);
        }
        device_bytes_ = device_bytes_ - slot_bytes(expert_slot_quota_) + slot_bytes(lo);
        expert_slot_quota_ = lo;
    } else {
        const auto quotas = spread_quotas(lo, slot_heat_);
        expert_slot_quota_ = lo;
        change_slot_layout(quotas);
    }
    resize::point("sized");
    report(diagnostics_, LogLevel::Info, "Expert offload: %d %sexpert slots per layer, %.2f GiB%s\n",
                 lo, file ? "file-backed " : "", held() / 1073741824.,
                 file ? " of cache backing" : " including wide staging");
    return held();
}

std::vector<int> ExpertResidency::uniform_quotas(int slots) const {
    std::vector<int> quotas(expert_slot_layers_, 0);
    for (int layer = 0; layer < expert_slot_layers_; ++layer) if (expert_slot_eligible_[layer]) quotas[layer] = slots;
    return quotas;
}

std::vector<placement::Layer> ExpertResidency::slot_geometry() const {
    std::vector<placement::Layer> layers(expert_slot_layers_);
    for (const auto& plane : expert_slot_planes_) layers[plane.layer].operands.push_back({std::size_t(plane.stride), plane.data.page_bytes()});
    return layers;
}

std::size_t ExpertResidency::layout_bytes(const std::vector<int>& quotas) const { return placement::bytes_for(slot_geometry(), quotas); }

// At least half the uniform quota, so that a layer can follow a change of topic.
std::vector<int> ExpertResidency::spread_quotas(int slots, const std::vector<double>& heat) const {
    const auto uniform = uniform_quotas(slots);
    if (heat.size() != std::size_t(expert_slot_layers_) * expert_slot_count_ || pooled()) return uniform;
    return placement::spread(slot_geometry(), expert_slot_count_, layout_bytes(uniform), slots / 2,
                             placement::shares(heat, expert_slot_count_));
}

std::size_t ExpertResidency::set_slot_quotas(const std::vector<int>& quotas) {
    unmap_shared_slots();
    if (quotas == slot_quotas_) return 0;
    const auto before = layout_bytes(slot_quotas_);
    std::vector<int> forward(expert_slot_layers_ * expert_slot_count_), reverse(forward.size());
    std::vector<unsigned> stamps(forward.size());
    expert_slot_map_.copy_to_host(forward.data(), expert_slot_map_.size());
    expert_slot_reverse_.copy_to_host(reverse.data(), expert_slot_reverse_.size());
    expert_slot_stamps_.copy_to_host(stamps.data(), expert_slot_stamps_.size());
    for (int layer = 0; layer < expert_slot_layers_; ++layer) {
        const int offset = layer * expert_slot_count_, lo = quotas[layer], held = slot_quotas_[layer];
        if (lo >= held) continue;
        std::vector<int> order(held);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            const bool populated_a = reverse[offset + a] >= 0, populated_b = reverse[offset + b] >= 0;
            if (populated_a != populated_b) return populated_a;
            return stamps[offset + a] > stamps[offset + b];
        });
        int victim = lo;
        for (int rank = 0; rank < lo; ++rank) {
            const int from = order[rank];
            if (from < lo || reverse[offset + from] < 0) continue;
            while (order[victim] >= lo) ++victim;
            const int to = order[victim++];
            for (auto& plane : expert_slot_planes_)
                if (plane.layer == layer) {
                    auto* address = static_cast<std::byte*>(plane.data.data());
                    CUDA_CHECK(cudaMemcpyAsync(address + to * plane.stride, address + from * plane.stride,
                                               plane.stride, cudaMemcpyDeviceToDevice, nullptr));
                }
            const int outgoing = reverse[offset + to];
            if (outgoing >= 0) forward[offset + outgoing] = -3;
            const int retained = std::exchange(reverse[offset + from], -1);
            reverse[offset + to] = retained;
            forward[offset + retained] = to;
            stamps[offset + to] = stamps[offset + from];
        }
        for (int slot = lo; slot < held; ++slot) {
            const int key = std::exchange(reverse[offset + slot], -1);
            if (key >= 0) forward[offset + key] = -3;
        }
    }
    CUDA_CHECK(synchronize_device());
    resize::point("moved");
    expert_slot_map_.copy_from_host(forward.data(), expert_slot_map_.size());
    expert_slot_reverse_.copy_from_host(reverse.data(), expert_slot_reverse_.size());
    expert_slot_stamps_.copy_from_host(stamps.data(), expert_slot_stamps_.size());
    resize::point("published");
    // Layers that give slots back shrink first, so that both layouts are never held at once.
    std::size_t changed = 0;
    for (auto& plane : expert_slot_planes_) {
        const auto now = plane.data.committed_bytes();
        plane.data.trim(std::size_t(quotas[plane.layer]) * plane.stride);
        changed += now - plane.data.committed_bytes();
    }
    for (auto& plane : expert_slot_planes_) {
        const auto now = plane.data.committed_bytes();
        plane.data.ensure(std::size_t(quotas[plane.layer]) * plane.stride, nullptr);
        changed += plane.data.committed_bytes() - now;
    }
    CUDA_CHECK(synchronize_device());
    device_bytes_ = device_bytes_ - before + layout_bytes(quotas);
    slot_quotas_ = quotas;
    expert_slot_quota_device_.copy_from_host(slot_quotas_.data(), slot_quotas_.size() * sizeof(int));
    return changed;
}

void ExpertResidency::change_slot_layout(const std::vector<int>& quotas) {
    const auto begin = std::chrono::steady_clock::now();
    const auto changed = set_slot_quotas(quotas);
    // The first size comes before the seed, which maps the shared slots itself.
    if (!replay_seed_.empty()) map_shared_slots();
    if (changed) layout_ms_per_byte_ =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count() / double(changed);
}

std::vector<int> ExpertResidency::better_slot_layout(const std::vector<double>& heat, double link_bytes_per_ms, double tokens) {
    const int experts = expert_slot_count_;
    if (!direct_expert_slots() || !adaptive_slots_ || pooled() || compact_decode() || host_driver_.filled() || !expert_slot_quota_ ||
        link_bytes_per_ms <= 0 || heat.size() != std::size_t(expert_slot_layers_) * experts) return {};
    auto quotas = spread_quotas(expert_slot_quota_, heat);
    double moved = 0;
    for (const auto& plane : expert_slot_planes_) {
        const auto was = plane.data.committed_bytes(), will = plane.data.mapped_bytes_for(std::size_t(quotas[plane.layer]) * plane.stride);
        moved += double(std::max(was, will) - std::min(was, will));
    }
    const auto geometry = slot_geometry();
    const double saved = placement::missed_bytes(geometry, experts, slot_quotas_, paths_, heat) -
                         placement::missed_bytes(geometry, experts, quotas, paths_, heat);
    layout_regret_ms_ = std::max(0., layout_regret_ms_ + saved * tokens / link_bytes_per_ms);
    report(diagnostics_, LogLevel::Debug, "Expert offload: another layout saves %.2f MB a token (%.1f ms so far), the change costs %.1f ms\n",
           saved / 1e6, layout_regret_ms_, moved * layout_ms_per_byte_);
    if (quotas == slot_quotas_ || layout_regret_ms_ <= moved * layout_ms_per_byte_) return {};
    layout_regret_ms_ = 0;
    return quotas;
}

std::size_t ExpertResidency::apply_slot_layout(const std::vector<int>& quotas, const std::vector<double>& heat, cudaStream_t stream) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(synchronize_device());
    slot_heat_ = heat;
    change_slot_layout(quotas);
    return slot_bytes(0) + layout_bytes(slot_quotas_);
}

void ExpertResidency::map_shared_slots() {
    // A prompt chunk empties these slots without a copy back: only a cache whose host copy holds every expert may use them.
    if (!shared_quotas_.empty() || !direct_expert_slots() || !adaptive_slots_ || pooled() || compact_decode() || host_driver_.filled() ||
        !expert_slot_quota_ ||
        !std::all_of(tiered_.begin(), tiered_.end(), [](const auto& plane) { return plane.buffer->host_backed(); }) ||
        !std::all_of(expert_slot_planes_.begin(), expert_slot_planes_.end(), [](const auto& plane) { return plane.data.can_borrow(); }))
        return;
    for (std::size_t l = 0; l < staged_chunks_.size(); ++l)
        if (staged_chunks_[l] && (l >= expert_slot_eligible_.size() || !expert_slot_eligible_[l])) return;
    std::vector<std::uint64_t> chunks;
    for (const auto& pool : pools_) for (std::size_t i = 0; i < pool.size(); ++i) chunks.push_back(pool[i]);
    auto quotas = placement::grow(slot_geometry(), expert_slot_count_, slot_quotas_, chunks.size() * TieredBuffer::kChunk,
                                  placement::shares(slot_heat_, expert_slot_count_));
    if (quotas == slot_quotas_) return;
    std::size_t next = 0;
    for (auto& plane : expert_slot_planes_) {
        const auto pages = plane.data.growth(std::size_t(quotas[plane.layer]) * plane.stride) / TieredBuffer::kChunk;
        plane.data.borrow(std::span(chunks).subspan(next, pages));
        next += pages;
    }
    shared_quotas_ = std::move(quotas);
    std::vector<int> device(slot_quotas_);
    device.insert(device.end(), slot_quotas_.begin(), slot_quotas_.end());
    device.insert(device.end(), shared_quotas_.begin(), shared_quotas_.end());
    device.push_back(0);
    expert_slot_quota_device_.copy_from_host(device.data(), device.size() * sizeof(int));
    const auto sum = [](const std::vector<int>& q) { return std::accumulate(q.begin(), q.end(), 0); };
    int least = expert_slot_count_;
    for (int layer = 0; layer < expert_slot_layers_; ++layer) if (expert_slot_eligible_[layer]) least = std::min(least, slot_quotas_[layer]);
    report(diagnostics_, LogLevel::Info, "Expert offload: %d expert slots, %d to %d in a layer, and %d in the staging area between prompts\n",
           sum(slot_quotas_), least, *std::max_element(slot_quotas_.begin(), slot_quotas_.end()), sum(shared_quotas_) - sum(slot_quotas_));
}

void ExpertResidency::take_back_staging(cudaStream_t stream) {
    int most = 0;
    for (int layer = 0; layer < expert_slot_layers_; ++layer) most = std::max(most, shared_quotas_[layer] - slot_quotas_[layer]);
    auto* live = static_cast<int*>(expert_slot_quota_device_.data());
    CUDA_CHECK(cuda_slots::take_back_slots(expert_slots(), live, live + expert_slot_layers_, live + 2 * expert_slot_layers_,
                                           expert_slot_layers_, expert_slot_count_, most, stream));
}

void ExpertResidency::unmap_shared_slots() {
    if (shared_quotas_.empty()) return;
    if (staging_loan_.lent) {
        take_back_staging(nullptr);
        CUDA_CHECK(synchronize_device());
    }
    for (auto& plane : expert_slot_planes_) plane.data.drop_borrowed();
    shared_quotas_.clear();
    staging_loan_ = {};
}

void ExpertResidency::share_staging(int routes, cudaStream_t stream) {
    if (shared_quotas_.empty()) return;
    int least = expert_slot_count_;
    for (int layer = 0; layer < expert_slot_layers_; ++layer) if (expert_slot_eligible_[layer]) least = std::min(least, slot_quotas_[layer]);
    const auto action = staging_loan_.before_step(routes, expert_slot_count_, least);
    if (action == placement::StagingLoan::Action::none) return;
    if (action == placement::StagingLoan::Action::take_back) return take_back_staging(stream);
    auto* live = static_cast<int*>(expert_slot_quota_device_.data());
    CUDA_CHECK(cuda_slots::lend_slots(live, live + 2 * expert_slot_layers_, expert_slot_layers_, stream));
}

// The load-time replay seed may have a different quota after prefill rebudgeting. Keep the adaptive entries that still fit.
void ExpertResidency::drop_slots_past_quota() {
    const std::size_t total = std::size_t(expert_slot_layers_) * expert_slot_count_;
    std::vector<int> forward(total), reverse(total);
    expert_slot_map_.copy_to_host(forward.data(), expert_slot_map_.size());
    expert_slot_reverse_.copy_to_host(reverse.data(), expert_slot_reverse_.size());
    for (int layer = 0; layer < expert_slot_layers_; ++layer) {
        const auto offset = std::size_t(layer) * expert_slot_count_;
        for (int slot = expert_slot_quota_; slot < expert_slot_count_; ++slot) {
            const int id = std::exchange(reverse[offset + slot], -1);
            if (id >= 0) forward[offset + id] = -1;
        }
    }
    expert_slot_map_.copy_from_host(forward.data(), expert_slot_map_.size());
    expert_slot_reverse_.copy_from_host(reverse.data(), expert_slot_reverse_.size());
}

bool ExpertResidency::set_compact_decode(bool enabled, cudaStream_t stream, bool retain_wide) {
    if (enabled == compact_decode()) return false;
    if (enabled && (paths_ != kWidthOnePaths || !direct_expert_slots() || pooled() || experts_file_backed() || draft_experts_tiered() ||
                    !host_policy_configured_ || host_driver_.filled() || !staging_bytes() ||
                    std::any_of(tiered_.begin(), tiered_.end(), [](const auto& plane) { return !plane.buffer->host_backed(); })))
        return false;
    CUDA_CHECK(synchronize_device());
    if (enabled) set_slot_quotas(uniform_quotas(expert_slot_quota_));
    auto tables = expert_slot_tables_;
    std::vector<ops::PackedExpertSlots> views(2 * expert_slot_layers_);
    expert_slot_banks_.copy_to_host(views.data(), expert_slot_banks_.size());
    if (enabled) {
        constexpr int slots = kWidthOnePaths;
        std::array<std::size_t, cuda_slots::kExpertSlotPlanes> sizes{}, offsets{};
        for (const auto& table : tables)
            for (int p = 0; p < table.plane_count; ++p)
                sizes[p] = std::max(sizes[p], std::size_t(table.planes[p].stride) * slots);
        std::size_t bytes = 0;
        for (std::size_t p = 0; p < sizes.size(); ++p) {
            offsets[p] = bytes;
            bytes += sizes[p];
        }
        const auto map_bytes = expert_slot_map_.size();
        const auto reclaim = staging_bytes();
        compact_wide_staging_ = reclaim;
        if (!bytes || bytes + map_bytes + TieredBuffer::kChunk >= reclaim) return false;
        DeviceBuffer staging(device_, bytes);
        DeviceBuffer mapping(device_, map_bytes);
        mapping.fill(0xff);
        if (!retain_wide) {
            for (const auto& plane : tiered_)
                for (std::size_t c = 0; c < plane.buffer->chunks(); ++c) plane.buffer->unstage(c);
            for (auto& window : pool_windows_) window.clear();
            for (auto& window : source_windows_) window.clear();
            pools_ = {};
            compact_cache_credit_ = reclaim - bytes - map_bytes - TieredBuffer::kChunk;
        }
        compact_experts_ = std::move(staging);
        compact_expert_map_ = std::move(mapping);
        auto* base = static_cast<unsigned char*>(compact_experts_.data());
        for (int layer = 0; layer < expert_slot_layers_; ++layer) {
            auto& table = tables[layer];
            if (!table.plane_count) continue;
            table.transient_of_expert = static_cast<int*>(compact_expert_map_.data()) + layer * expert_slot_count_;
            for (int p = 0; p < table.plane_count; ++p) table.planes[p].transient = base + offsets[p];
            const auto transient = [&](const std::uint8_t* resident) -> const std::uint8_t* {
                for (int p = 0; resident && p < table.plane_count; ++p)
                    if (table.planes[p].slots == resident) return table.planes[p].transient;
                return nullptr;
            };
            for (int side = 0; side < 2; ++side) {
                auto& view = views[2 * layer + side];
                view.transient_slots = table.transient_of_expert;
                view.transient_codes = transient(view.codes);
                view.transient_groups = transient(view.groups);
                view.transient_scales = transient(view.scales);
            }
        }
    } else {
        // Drop the extra adaptive slots before bringing back the wide pools.
        begin_host_policy(stream);
        for (auto& view : views) {
            view.transient_slots = nullptr;
            view.transient_codes = view.transient_groups = view.transient_scales = nullptr;
        }
        compact_experts_ = {};
        compact_expert_map_ = {};
        if (std::exchange(compact_cache_credit_, 0)) stage(expert_slot_count_);
    }
    expert_slots_.copy_from_host(tables.data(), expert_slots_.size());
    expert_slot_banks_.copy_from_host(views.data(), expert_slot_banks_.size());
    return true;
}

std::vector<unsigned long long> ExpertResidency::replay_counters() {
    std::vector<unsigned long long> stats(9);
    if (expert_slot_stats_.size()) expert_slot_stats_.copy_to_host(stats.data(), stats.size()*sizeof(stats[0]));
    stats[5] += dma_stage_bytes_;
    stats.erase(stats.begin()+6); // private byte budget counter
    return stats;
}

std::array<unsigned long long, 4> ExpertResidency::expert_slot_statistics(bool reset) {
    std::array<unsigned long long, 4> stats{};
    if (expert_slot_stats_.size()) {
        expert_slot_stats_.copy_to_host(stats.data(), sizeof(stats));
        if (reset) {
            expert_slot_stats_.fill(0);
            dma_stage_bytes_ = 0;
        }
    }
    return stats;
}

double ExpertResidency::chunk_score(std::size_t plane, std::size_t chunk, const std::vector<double>& heat, int experts) const {
    const auto& [buffer, layer] = tiered_[plane];
    const double per_expert = double(buffer->size()) / experts;
    const double first = double(chunk * TieredBuffer::kChunk), end = first + TieredBuffer::kChunk;
    const int e0 = int(first / per_expert), e1 = std::min(experts - 1, int((end - 1) / per_expert));
    double score = 0;
    for (int e = e0; e <= e1; ++e) {
        const double overlap = std::min(end, (e + 1) * per_expert) - std::max(first, e * per_expert);
        score += heat[std::size_t(layer) * experts + e] * std::max(0.0, overlap);
    }
    return score;
}

std::pair<double, double> ExpertResidency::marginal_expert_bytes(const std::vector<double>& heat, int experts) const {
    if (direct_expert_slots()) {
        std::vector<int> slots(expert_slot_layers_ * expert_slot_count_);
        expert_slot_map_.copy_to_host(slots.data(), expert_slot_map_.size());
        std::vector<std::size_t> rank(expert_slot_layers_);
        for (const auto& plane : expert_slot_planes_) rank[plane.layer] += plane.stride;
        double cold = 0, hot = 0, rank_bytes = 0;
        const bool can_shrink = expert_slot_quota_ > 0;
        for (int layer = 0; layer < expert_slot_layers_; ++layer) {
            if (!rank[layer] || std::size_t(layer + 1) * experts > heat.size()) continue;
            double least = std::numeric_limits<double>::infinity(), greatest = 0;
            int populated = 0;
            for (int id = 0; id < experts; ++id) {
                const int key = layer * experts + id;
                if (slots[key] >= 0) {
                    least = std::min(least, heat[key]);
                    ++populated;
                } else {
                    greatest = std::max(greatest, heat[key]);
                }
            }
            // A resize adds or removes one slot in every layer. Express its
            // byte-weighted value in the allocator's common 2 MiB unit.
            const int quota = host_driver_.filled() ? expert_slot_quota_ : slot_quotas_[layer];
            if (populated >= quota && populated) cold += rank[layer] * least;
            if (populated >= quota && populated < experts) hot += rank[layer] * greatest;
            rank_bytes += rank[layer];
        }
        const auto unit = rank_bytes ? TieredBuffer::kChunk / rank_bytes : 0.;
        return {can_shrink ? unit * cold : std::numeric_limits<double>::infinity(), unit * hot};
    }
    double weakest_resident = std::numeric_limits<double>::infinity(), best_host = 0;
    for (std::size_t p = 0; p < tiered_.size(); ++p) {
        const auto& [buffer, layer] = tiered_[p];
        if (std::size_t(layer + 1) * experts > heat.size()) continue;
        for (std::size_t chunk = 0; chunk < buffer->chunks(); ++chunk) {
            const auto score = chunk_score(p, chunk, heat, experts);
            if (buffer->on_device(chunk)) weakest_resident = std::min(weakest_resident, score);
            else best_host = std::max(best_host, score);
        }
    }
    return {weakest_resident, best_host};
}

void ExpertResidency::stage(int experts) {
    const RegionScope scope(region_.id());
    int layers = 0;
    for (const auto& plane : tiered_) layers = std::max(layers, plane.layer + 1);
    std::vector<std::size_t> host(layers, 0), total(layers, 0);
    for (const auto& [buffer, layer] : tiered_) {
        total[layer] += buffer->chunks();
        for (std::size_t c = 0; c < buffer->chunks(); ++c) host[layer] += !buffer->on_device(c);
    }
    // Each pool keeps at least one chunk, so a captured copy of a layer with no host chunk (its
    // node is disabled, but it exists) always has valid memory behind its addresses.
    std::array<std::size_t, 3> need{1, 1, draft_tier_ >= 0 ? 1u : 0u}, capacity = need;
    for (int l = 0; l < layers; ++l) {
        const int pool = stage_pool(l);
        need[pool] = std::max(need[pool], host[l]);
        capacity[pool] = std::max(capacity[pool], total[l]);
    }
    for (int p = 0; p < 3; ++p) pools_[p] = DeviceChunks(device_, need[p]);
    if (!stage_tables_.size()) {
        for (int p = 0; p < 3; ++p) pool_windows_[p] = ChunkWindow(device_, capacity[p]);
        source_windows_.clear();
        for (int l = 0; l < layers; ++l) source_windows_.emplace_back(device_, total[l]);
        std::vector<StageLayer> tables(layers);
        if (cold_slots_) {
            std::size_t offset = 0;
            for (int layer = 0; layer < layers; ++layer) {
                auto& table = tables[layer];
                table.cache = static_cast<unsigned char*>(cold_cache_.data()) + offset;
                table.cache_keys = static_cast<int*>(cold_keys_.data()) + layer * cold_slots_;
                table.cache_slots = cold_slots_;
                table.cache_rank_stride = cold_cache_auto() ? cold_rank_stride_ : cold_layer_stride_[layer];
                if (cold_cache_auto()) {
                    table.cache_quota = static_cast<const int*>(cold_control_.data());
                    table.cache_seen = static_cast<int*>(cold_seen_.data()) + layer * cold_experts_;
                    table.cache_stats = static_cast<unsigned long long*>(cold_stats_.data());
                }
                offset += cold_layer_stride_[layer] * (cold_cache_auto() ? 1 : cold_slots_);
            }
        }
        for (const auto& [buffer, layer] : tiered_) {
            auto& flags = residency_.emplace_back(device_, buffer->chunks());
            auto& table = tables[layer];
            if (table.planes == kMaxStagePlanes) throw std::runtime_error("too many tiered expert planes in a layer");
            table.plane[table.planes++] = {static_cast<const unsigned char*>(buffer->host_view()),
                                           static_cast<unsigned char*>(buffer->data()),
                                           static_cast<const unsigned char*>(flags.data()),
                                           static_cast<long long>(buffer->size() / experts), int(buffer->chunks()),
                                           table.cache_stride};
            if (!buffer->host_backed()) table.plane[table.planes - 1].host_of = pool_table(pool_plane_.at(buffer));
            table.cache_stride += buffer->size() / experts;
            if (buffer->size() % experts || (buffer->size() / experts) % 16)
                throw std::runtime_error("tiered expert plane is not a whole number of aligned experts");
        }
        stage_tables_ = DeviceBuffer(device_, tables.size() * sizeof(StageLayer));
        stage_tables_.copy_from_host(tables.data(), tables.size() * sizeof(StageLayer));
    }
    for (int p = 0; p < 3; ++p)
        for (std::size_t i = 0; i < pools_[p].size(); ++i) pool_windows_[p].map(i, pools_[p][i]);
    staged_chunks_.assign(layers, 0);
    slots_.assign(tiered_.size(), {});
    for (std::size_t index = 0; index < tiered_.size(); ++index) {
        const auto& [buffer, layer] = tiered_[index];
        std::vector<unsigned char> resident(buffer->chunks());
        slots_[index].assign(buffer->chunks(), -1);
        for (std::size_t c = 0; c < buffer->chunks(); ++c) {
            resident[c] = buffer->on_device(c);
            if (resident[c]) continue;
            auto& used = staged_chunks_[layer];
            slots_[index][c] = int(used);
            buffer->stage(c, pools_[stage_pool(layer)][used]);
            if (buffer->host_backed()) source_windows_[layer].map(used, buffer->host_handle(c));
            ++used;
        }
        residency_[index].copy_from_host(resident.data(), resident.size());
    }
    // The tables' addresses are fixed; only each layer's host chunk count changes.
    std::vector<StageLayer> tables(layers);
    stage_tables_.copy_to_host(tables.data(), tables.size() * sizeof(StageLayer));
    for (int l = 0; l < layers; ++l) tables[l].host_chunks = int(staged_chunks_[l]);
    stage_tables_.copy_from_host(tables.data(), tables.size() * sizeof(StageLayer));
    stage_host_ = tables;
    if (cold_keys_.size()) cold_keys_.fill(0xff);
    // A layer with no host chunk still maps its first source slot (see the pools above).
    for (const auto& [buffer, layer] : tiered_)
        if (!staged_chunks_[layer] && buffer->chunks() && buffer->host_backed()) source_windows_[layer].map(0, buffer->host_handle(0));
}

bool ExpertResidency::prefill_layer_ram_covered(int layer) const {
    if (experts_file_backed() || layer < 0 ||
        layer >= int(expert_slot_eligible_.size()) || !expert_slot_eligible_[layer]) return false;
    if (!pooled()) return true;
    if (!host_driver_.filled()) {
        // A reset invalidates the host directory. Only complete RAM backing
        // can service any selection until the next publication.
        for (int e = 0; e < expert_slot_count_; ++e)
            if (!store_->in_ram(layer, e)) return false;
        return true;
    }
    if (pool_covered_) return true;
    const auto* slots = static_cast<const int*>(host_forward_.data()) + std::size_t(layer) * expert_slot_count_;
    for (int expert = 0; expert < expert_slot_count_; ++expert)
        if (slots[expert] < 0 && !store_->in_ram(layer, expert)) return false;
    return true;
}

void ExpertResidency::stage_layer(int layer, cudaStream_t stream) const {
    if (!layer_staged(layer) || staging_suspended_) return;
    if (staging_loan_.lent) throw std::logic_error("the expert staging area is lent to the slots");
    if (layer < int(expert_slot_eligible_.size()) && expert_slot_eligible_[layer]) {
        // DMA checks coverage for this layer using the published directory.
        // A file miss elsewhere in the model need not disable this batch.
        if (stage_layer_dma(layer, stream)) return;
        CUDA_CHECK(stage_slot_layer(expert_slots(), stage_tables(), layer, expert_slot_count_, stream));
        if (pooled()) stage_layer_pooled(layer, stream);
        return;
    }
    const std::size_t chunks = staged_chunks_[layer];
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (const auto error = cudaStreamIsCapturing(stream, &capture); error != cudaSuccess)
        throw std::runtime_error(std::string("expert staging capture status: ") + cudaGetErrorString(error));
    // A capture always records the copy (at least one chunk); update_copies sets its live size.
    if (!chunks && capture == cudaStreamCaptureStatusNone) return;
    if (const auto error = cudaMemcpyAsync(pool_windows_[stage_pool(layer)].data(), source_windows_[layer].data(),
                                           std::max<std::size_t>(chunks, 1) * TieredBuffer::kChunk, cudaMemcpyDefault, stream);
        error != cudaSuccess)
        throw std::runtime_error(std::string("expert staging copy: ") + cudaGetErrorString(error));
}

std::size_t ExpertResidency::staged_weight_bytes() const {
    std::size_t chunks = 0;
    for (auto layer : staged_chunks_) chunks += layer;
    return chunks * TieredBuffer::kChunk;
}

double ExpertResidency::measure_staging_bandwidth(cudaStream_t stream) const {
    const auto largest = std::max_element(staged_chunks_.begin(), staged_chunks_.end());
    if (largest == staged_chunks_.end() || !*largest) return 0;
    const auto start = std::chrono::steady_clock::now();
    stage_layer(int(largest - staged_chunks_.begin()), stream);
    if (const auto error = cudaStreamSynchronize(stream); error != cudaSuccess)
        throw std::runtime_error(std::string("expert staging bandwidth: ") + cudaGetErrorString(error));
    const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return *largest * TieredBuffer::kChunk / std::max(0.001, elapsed);
}

long long ExpertResidency::staged_copy_bytes(const void* destination, const void* source) const {
    for (std::size_t l = 0; l < source_windows_.size(); ++l)
        if (source == source_windows_[l].data() && source_windows_[l].slots() && destination == pool_windows_[stage_pool(int(l))].data())
            return (long long)(staged_chunks_[l] * TieredBuffer::kChunk);
    return -1;
}

double ExpertResidency::resident_share(const std::vector<double>& counts, int experts) const {
    double device = 0, total = 0;
    std::vector<int> slot_map;
    if (direct_expert_slots()) {
        slot_map.resize(expert_slot_layers_ * expert_slot_count_);
        expert_slot_map_.copy_to_host(slot_map.data(), expert_slot_map_.size());
    }
    for (const auto& [buffer, layer] : tiered_) {
        const double per_expert = double(buffer->size()) / experts;
        for (int e = 0; e < experts; ++e) {
            const double weight = counts[std::size_t(layer) * experts + e];
            if (!weight) continue;
            if (!slot_map.empty()) {
                total += weight * per_expert;
                if (slot_map[std::size_t(layer) * experts + e] >= 0) device += weight * per_expert;
                continue;
            }
            const double first = e * per_expert, end = first + per_expert;
            double resident = 0;
            for (auto c = std::size_t(first / TieredBuffer::kChunk); c * TieredBuffer::kChunk < end; ++c)
                if (buffer->on_device(c))
                    resident += std::min(end, double((c + 1) * TieredBuffer::kChunk)) - std::max(first, double(c * TieredBuffer::kChunk));
            device += weight * resident;
            total += weight * per_expert;
        }
    }
    return total ? device / total : 1.0;
}



// ---- the shared placement policy on the host -------------------------------------------------------------------

std::size_t ExpertResidency::layer_physical(int layer, int slots) const {
    std::size_t bytes = 0;
    for (const auto& plane : expert_slot_planes_)
        if (plane.layer == layer) bytes += plane.data.mapped_bytes_for(std::size_t(slots) * plane.stride);
    return bytes;
}

void ExpertResidency::configure_host_policy(const HostPolicy& parameters) {
    host_parameters_ = parameters;
    host_policy_configured_ = true;
}

void ExpertResidency::begin_host_policy(cudaStream_t stream) {
    if (!host_policy_configured_ || !direct_expert_slots()) return;
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (copy_stream_) CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
    // The uniform layout of the paired replays is what restore_expert_seed rebuilds.
    if (host_driver_.filled()) {
        for (auto& plane : expert_slot_planes_)
            plane.data.trim(std::size_t(expert_slot_quota_) * plane.stride);
        for (auto& plane : expert_slot_planes_)
            plane.data.ensure(std::size_t(expert_slot_quota_) * plane.stride, stream);
        drop_slots_past_quota();        // their memory was given back above
    } else {
        CUDA_CHECK(synchronize_device());
        set_slot_quotas(uniform_quotas(expert_slot_quota_));
    }
    host_driver_.discard();
    host_swaps_ = host_hits_ = host_misses_ = host_vram_only_hits_ = host_exchanges_ = 0;
    copies_pending_ = false;
}

void ExpertResidency::fill_host_policy(std::span<const std::int32_t> prompt_counts, int prompt_tokens, cudaStream_t stream) {
    if (!host_policy_configured_ || !direct_expert_slots()) return;
    const int layers = expert_slot_layers_, experts = expert_slot_count_;
    if (prompt_counts.size() != std::size_t(layers) * experts) throw std::invalid_argument("route counts do not match the slot layout");
    if (!copy_stream_) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&copy_done_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&maps_done_, cudaEventDisableTiming));
    }
    host_layers_.clear();
    std::vector<shifter_native::residency::Driver::Layer> geometry;
    std::uint64_t grant = 0;
    for (int layer = 0; layer < layers; ++layer) {
        if (!expert_slot_eligible_[layer]) continue;
        std::uint64_t bytes = 0, committed = 0;
        for (const auto& plane : expert_slot_planes_)
            if (plane.layer == layer) { bytes += plane.stride; committed += plane.data.mapped_bytes_for(std::size_t(expert_slot_quota_) * plane.stride); }
        host_layers_.push_back(layer);
        geometry.push_back({std::size_t(layer), bytes});
        grant += committed;
    }
    if (host_layers_.empty()) return;
    if (!host_driver_.filled()) {
        CUDA_CHECK(synchronize_device());
        set_slot_quotas(uniform_quotas(expert_slot_quota_));
    }
    {   // every token uses the same number of experts in every layer
        long long routed = 0;
        for (int e = 0; e < experts; ++e) routed += prompt_counts[std::size_t(host_layers_.front()) * experts + e];
        prompt_tokens = int(std::max<long long>(1, routed / paths_));
    }
    grant += compact_cache_credit_;
    shifter_native::residency::Parameters parameters;
    parameters.lag = host_parameters_.lag;
    parameters.hysteresis = host_parameters_.hysteresis;
    parameters.budget_bytes = host_parameters_.budget_bytes;
    parameters.rule.keep = host_parameters_.heat_keep;
    parameters.seed_tokens = host_parameters_.seed_tokens;
    parameters.exchange = host_parameters_.exchange;
    parameters.ram_victims = pooled();      // decision D1: a swap victim must have a RAM block to be dropped for free
    host_driver_.configure(geometry, experts, grant, host_parameters_.max_slots ? host_parameters_.max_slots : experts - 1, parameters);
    // The rounding of mapped pages can make the sum of the layers exceed the grant.
    const auto placement = host_driver_.fill_within(grant, [&] {
        for (const int layer : host_layers_)
            for (int e = 0; e < experts; ++e)
                host_driver_.seed_counts(std::size_t(layer), e, prompt_counts[std::size_t(layer) * experts + e], prompt_tokens);
    }, [&] {
        std::uint64_t physical = 0;
        for (const int layer : host_layers_) physical += layer_physical(layer, host_driver_.capacity(std::size_t(layer)) + host_driver_.spares());
        return physical;
    });
    host_driver_.log_fill(placement);
    // Grow the planes to what the ranking asks, install the residents that are not already in place, then trim.
    const std::size_t total = std::size_t(layers) * experts;
    std::vector<int> forward(total, -1), reverse(total, -1);
    for (const auto& p : placement) {
        const int layer = host_layers_[std::size_t(p.layer)];
        reverse[std::size_t(layer) * experts + p.slot] = p.expert;
        forward[std::size_t(layer) * experts + p.expert] = p.slot;
    }
    int widest = 0;
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<std::vector<int>> kept;
    pool_covered_ = false;
    if (pooled()) {
        // The experts RAM keeps (decision D2, once per ranking); `kept[i]` belongs to policy layer i.
        const auto plan = host_driver_.plan_ram(std::uint64_t(store_->blocks()) * store_->block_bytes(), store_->block_bytes());
        kept.assign(std::size_t(layers), {});
        for (std::size_t i = 0; i < host_layers_.size(); ++i) kept[std::size_t(host_layers_[i])] = plan[i];
    }
    // Layers that give slots back shrink first, so the layers that take them never exceed the grant.
    for (const int layer : host_layers_) {
        const int slots = host_driver_.capacity(std::size_t(layer)) + host_driver_.spares();
        if (slots < expert_slot_quota_)
            for (auto& plane : expert_slot_planes_)
                if (plane.layer == layer) plane.data.trim(std::size_t(slots) * plane.stride);
    }
    for (const int layer : host_layers_) {
        const int slots = host_driver_.capacity(std::size_t(layer)) + host_driver_.spares();
        widest = std::max(widest, slots);
        if (slots > expert_slot_quota_)
            for (auto& plane : expert_slot_planes_)
                if (plane.layer == layer) plane.data.ensure(std::size_t(slots) * plane.stride, stream);
    }
    std::vector<int> old_reverse(total), dirty(total);
    expert_slot_reverse_.copy_to_host(old_reverse.data(), expert_slot_reverse_.size());
    for (std::size_t i = 0; i < total; ++i) dirty[i] = old_reverse[i] == reverse[i] ? -1 : reverse[i];
    expert_slot_stamps_.fill(0);
    expert_slot_clock_.fill(0);
    expert_slot_heat_.fill(0);
    expert_slot_heat_epochs_.fill(0);
    expert_slot_stats_.fill(0);
    dma_stage_bytes_ = 0;
    expert_slot_map_.copy_from_host(forward.data(), expert_slot_map_.size());
    expert_slot_reverse_.copy_from_host(dirty.data(), expert_slot_reverse_.size());
    CUDA_CHECK(synchronize_device());
    // Residents without a RAM block yet are copied from the file after the seed kernel (which skips them).
    auto from_file = collect_unseeded(dirty);
    CUDA_CHECK(seed_slot_layers(expert_slots(), stage_tables(), expert_slot_layers_, std::max(widest, expert_slot_quota_), stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (pooled()) {
        const auto start = std::chrono::steady_clock::now();
        pool_stats_.file_bytes += store_->repack(kept);
        sync_pool_pointers();
        pool_flush(from_file, stream);
        pool_stats_.fill_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        std::size_t uncovered = 0;      // experts neither on the device nor in RAM: only the file has them
        for (const int layer : host_layers_)
            for (int e = 0; e < experts; ++e) uncovered += forward[std::size_t(layer) * experts + e] < 0 && !store_->in_ram(layer, e);
        pool_covered_ = uncovered == 0;
        report(diagnostics_, LogLevel::Info, "Expert store: %u RAM blocks, %.2f GiB read, %zu experts only in the file\n",
               store_->blocks(), pool_stats_.file_bytes / 1073741824., uncovered);
    }
    expert_slot_reverse_.copy_from_host(reverse.data(), expert_slot_reverse_.size());
    CUDA_CHECK(synchronize_device());
    host_forward_ = PinnedHostBuffer(total * sizeof(int));
    host_reverse_ = PinnedHostBuffer(total * sizeof(int));
    std::copy(forward.begin(), forward.end(), static_cast<int*>(host_forward_.data()));
    std::copy(reverse.begin(), reverse.end(), static_cast<int*>(host_reverse_.data()));
}

// Copy a VRAM-only expert into the RAM block of the expert that replaced it.
void ExpertResidency::demote_expert(int layer, int incoming, int victim, int victim_slot) {
    const int experts = expert_slot_count_;
    const auto& table = expert_slot_tables_[std::size_t(layer)];
    for (int plane = 0; plane < table.plane_count; ++plane) {
        const auto& operand = table.planes[plane];
        if (!operand.host_of) continue;      // this plane keeps a complete RAM copy
        auto* row = cpu_ptrs_.data() + std::size_t(operand_gid_[layer][plane]) * experts;
        auto* block = const_cast<unsigned char*>(row[incoming]);
        if (!block || row[victim]) throw std::logic_error("an exchange needs the incoming expert's RAM block");
        CUDA_CHECK(cudaMemcpyAsync(block, operand.slots + std::size_t(victim_slot) * operand.stride,
                                   std::size_t(operand.stride), cudaMemcpyDefault, copy_stream_));
        row[victim] = block;
        row[incoming] = nullptr;
    }
    store_->transfer_block(layer, incoming, victim);
    ++host_exchanges_;
}

// Move the kernels' address of the block to the expert that now owns it.
void ExpertResidency::publish_exchange(int layer, int incoming, int victim) {
    auto* view = static_cast<const unsigned char**>(pool_ptrs_.data());
    for (const int gid : operand_gid_[std::size_t(layer)]) {
        if (gid < 0) continue;
        auto* row = view + std::size_t(gid) * std::size_t(expert_slot_count_);
        row[victim] = row[incoming];
        row[incoming] = nullptr;
    }
}

std::array<int, 40> ExpertResidency::read_width_one_miss_report(int layer) const {
    std::array<int, 40> report;
    static_assert(cuda_slots::kWidthOneRouteReport + kWidthOnePaths == report.size());
    const auto* jobs = static_cast<const int*>(expert_slot_jobs_.data()) + layer * (2 * expert_slot_count_ + 1);
    CUDA_CHECK(cudaMemcpy(report.data(), jobs, sizeof(report), cudaMemcpyDeviceToHost));
    return report;
}

void ExpertResidency::read_width_one_routes(std::int32_t* destination, cudaStream_t stream) const {
    const auto* reports = static_cast<const int*>(expert_slot_jobs_.data()) + cuda_slots::kWidthOneRouteReport;
    constexpr std::size_t row = kWidthOnePaths * sizeof(int);
    CUDA_CHECK(cudaMemcpy2DAsync(destination, row, reports, (2 * expert_slot_count_ + 1) * sizeof(int),
                                row, expert_slot_layers_, cudaMemcpyDeviceToHost, stream));
}

void ExpertResidency::step_host_policy(std::span<const std::int32_t> counts, cudaStream_t stream, bool route_ids) {
    if (!host_driver_.filled()) return;
    if (route_ids && paths_ != kWidthOnePaths) throw std::logic_error("the width-one report holds eight routes");
    const int experts = expert_slot_count_;
    auto* forward = static_cast<int*>(host_forward_.data());
    auto* reverse = static_cast<int*>(host_reverse_.data());
    std::vector<char> touched;
    std::vector<shifter_native::residency::Publication> leaving;
    const auto published = shifter_native::experts::publish_decode_slots(host_driver_, [&] {
        if (copies_pending_) CUDA_CHECK(cudaStreamWaitEvent(stream, copy_done_, 0));
        touched.resize(std::size_t(expert_slot_layers_));
    }, [&](const auto& p) {
        const int layer = host_layers_[std::size_t(p.layer)];
        const std::size_t base = std::size_t(layer) * experts;
        shifter_native::residency::publish_swap(p, forward + base, reverse + base);
        touched[std::size_t(layer)] = 1;
        if (p.move == shifter_native::residency::Move::Promote) leaving.push_back(p);
        // Every step that may still look up the incoming expert's block has finished, and none looked up the victim's.
        if (p.move == shifter_native::residency::Move::Demote) publish_exchange(layer, p.expert, p.victim);
    });
    if (published) {
        for (int layer = 0; layer < expert_slot_layers_; ++layer) {
            if (!touched[std::size_t(layer)]) continue;
            const std::size_t base = std::size_t(layer) * experts;
            CUDA_CHECK(cudaMemcpyAsync(static_cast<int*>(expert_slot_map_.data()) + base, forward + base, experts * sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(static_cast<int*>(expert_slot_reverse_.data()) + base, reverse + base, experts * sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
        }
    }
    if (!leaving.empty()) {
        // The blocks change hands after the new maps and all earlier work: until then a reader may use the old bytes.
        CUDA_CHECK(cudaEventRecord(maps_done_, stream));
        CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, maps_done_, 0));
        for (const auto& p : leaving) demote_expert(host_layers_[std::size_t(p.layer)], p.expert, p.victim, p.victim_slot);
        CUDA_CHECK(cudaEventRecord(copy_done_, copy_stream_));
        copies_pending_ = true;
    }
    std::vector<shifter_native::residency::Route> routes;
    if (route_ids) routes.reserve(host_layers_.size() * kWidthOnePaths);
    for (std::size_t i = 0; i < host_layers_.size(); ++i) {
        const int layer = host_layers_[i];
        if (route_ids) {
            std::array<int, kWidthOnePaths> ids;
            std::copy_n(counts.data() + layer * ids.size(), ids.size(), ids.begin());
            std::sort(ids.begin(), ids.end());
            for (const auto id : ids)
                if (id >= 0 && id < experts) routes.push_back({int(i), id, 1});
        } else {
            for (int e = 0; e < experts; ++e)
                if (const auto n = counts[std::size_t(layer) * experts + e]; n > 0) routes.push_back({int(i), e, n});
        }
    }
    const auto result = shifter_native::experts::stage_decode_promotions(host_driver_, routes, [](const auto&) {
        throw std::logic_error("the staging ring holds no slots of the cache");       // no route names one
    }, [&](const auto& swap) {
        const int layer = host_layers_[std::size_t(swap.layer)];
        const auto& table = expert_slot_tables_[std::size_t(layer)];
        for (int plane = 0; plane < table.plane_count; ++plane) {
            const auto& operand = table.planes[plane];
            const auto* source = operand.host_of
                ? cpu_ptrs_[std::size_t(operand_gid_[layer][plane]) * experts + swap.expert]
                : operand.source + std::size_t(swap.expert) * operand.stride;
            if (!source) throw std::logic_error("a swap's incoming expert has no RAM block");
            CUDA_CHECK(cudaMemcpyAsync(operand.slots + std::size_t(swap.slot) * operand.stride,
                                       source, std::size_t(operand.stride), cudaMemcpyDefault, copy_stream_));
        }
        ++host_swaps_;
    });
    host_hits_ += result.hits;
    host_vram_only_hits_ += result.vram_only_hits;
    host_misses_ += result.misses;
    if (!result.issued.empty()) {
        CUDA_CHECK(cudaEventRecord(copy_done_, copy_stream_));
        copies_pending_ = true;
    }
}


// ---- the RAM-limited expert store (recipes/shared/native/common/host_store.h) ----------------------------------------
// Routed-expert planes have no pinned copy. RAM is a pool of equal blocks (one expert of any layer: its pooled planes at
// fixed offsets); a place table maps (layer, expert) to a block and is published to the kernels as per-plane arrays of
// addresses (null: no block). Places change only when the placement ranking runs (decision D2).

// The slot copies the seed kernel will skip because the expert has no RAM block: `keys[layer * experts + slot]` is the
// expert to place (negative: nothing). The caller reads them from the file after the kernel.
std::vector<ExpertResidency::PoolCopy> ExpertResidency::collect_unseeded(const std::vector<int>& keys) const {
    std::vector<PoolCopy> copies;
    if (!pooled()) return copies;
    const int experts = expert_slot_count_;
    for (std::size_t layer = 0; layer < pool_layers_.size(); ++layer) {
        if (pool_layers_[layer].empty()) continue;
        const auto& table = expert_slot_tables_[layer];
        for (int slot = 0; slot < experts; ++slot) {
            const int expert = keys[layer * std::size_t(experts) + std::size_t(slot)];
            if (expert < 0 || store_->in_ram(int(layer), expert)) continue;
            for (int p = 0; p < table.plane_count; ++p) {
                const int gid = operand_gid_[layer][std::size_t(p)];
                if (gid >= 0)
                    copies.push_back({int(layer), pool_operands_[std::size_t(gid)].plane, expert,
                                      table.planes[p].slots + std::size_t(slot) * std::size_t(table.planes[p].stride)});
            }
        }
    }
    return copies;
}

std::array<std::uint64_t, 8> ExpertResidency::partial_statistics() const {
    std::array<std::uint64_t, 8> counts{pool_stats_.file_bytes, pool_stats_.file_experts};
    counts[6] = host_vram_only_hits_;
    counts[7] = host_exchanges_;
    if (!pooled() || !host_driver_.filled()) return counts;
    const auto* forward = static_cast<const int*>(host_forward_.data());
    for (const int layer : host_layers_)
        for (int expert = 0; expert < expert_slot_count_; ++expert) {
            const bool device = forward[std::size_t(layer) * expert_slot_count_ + expert] >= 0;
            const bool ram = store_->in_ram(layer, expert);
            ++counts[2 + (device ? (ram ? 2 : 0) : (ram ? 1 : 3))];
        }
    return counts;
}

void ExpertResidency::seal_partial_store() {
    const auto counts = partial_statistics();
    // A small stage may keep all its experts in VRAM: what matters is that none is without a home.
    if (counts[5] || counts[2] + counts[3] + counts[4] == 0)
        throw std::runtime_error("CUDA expert coverage does not fit strict partial placement: " +
                                 std::to_string(counts[5]) + " experts uncovered");
    pool_input_.reset();
}

void ExpertResidency::enable_pool(const std::filesystem::path& model, std::size_t bytes) {
    pool_file_ = model;
    pool_bytes_ = bytes;
}

int ExpertResidency::register_pool_plane(int layer, BankField& field, int experts, long long stride, int operand, int row_bytes,
                                         int tile_bytes, long long rows) {
    const auto& source = field.file_source;
    // The file stores an expert's plane in runs (a gate and an up half) or interleaved (q with r): the loader reads it
    // through Field::read, which gathers either; an inline or transformed plane has no file source to read.
    if (source.segments.empty() || !source.values.empty() || source.transform != qwen4_artifact::Field::Transform::None ||
        source.bytes != std::size_t(stride) * std::size_t(experts))
        throw std::invalid_argument("the RAM-limited expert store cannot read this expert plane from the model file");
    pool_fields_.resize(std::max<std::size_t>(pool_fields_.size(), std::size_t(pool_operands_.size()) + 1));
    pool_fields_[pool_operands_.size()] = &field;
    auto& layer_planes = pool_layers_.at(std::size_t(layer));
    if (layer_planes.size() >= std::size_t(kMaxStagePlanes)) throw std::invalid_argument("too many pooled expert planes in a layer");
    const int gid = int(pool_operands_.size());
    pool_operands_.push_back({gid, layer, int(layer_planes.size()), stride, source.segments.front()[0], row_bytes, tile_bytes, rows});
    layer_planes.push_back(gid);
    pool_plane_[&field.tiered] = gid;
    operand_gid_.at(std::size_t(layer)).at(std::size_t(operand)) = gid;
    return gid;
}

void ExpertResidency::finish_pool(int layers, int experts) {
    constexpr std::uint64_t staging = 128ull << 20;
    std::uint64_t block = 0;
    std::vector<std::vector<shifter_native::host::Plane>> layout(static_cast<std::size_t>(layers));
    for (int layer = 0; layer < layers; ++layer) {
        std::uint64_t offset = 0;
        for (const int gid : pool_layers_[std::size_t(layer)]) {
            const auto& plane = pool_operands_[std::size_t(gid)];
            layout[std::size_t(layer)].push_back({offset, std::uint64_t(plane.stride), plane.file_offset});
            offset += (std::uint64_t(plane.stride) + 255) / 256 * 256;
        }
        block = std::max(block, offset);
    }
    if (!block || pool_bytes_ <= staging + block) throw std::invalid_argument("the RAM grant of the expert store is too small");
    const auto blocks = unsigned((pool_bytes_ - staging) / block);
    pool_input_ = std::make_unique<io::ReadOnlyFile>(pool_file_);
    const auto per_chunk = unsigned(std::max<std::uint64_t>(1, (256ull << 20) / block));
    store_->configure(&pool_reader_, layers, experts, block, per_chunk);
    for (int layer = 0; layer < layers; ++layer)
        if (!layout[std::size_t(layer)].empty()) store_->add_layer(layer, std::move(layout[std::size_t(layer)]));
    store_->set_loader([this](int layer, int plane, int expert, std::byte* destination) {
        if (!pool_input_) throw std::runtime_error("expert file reads are disabled after partial placement");
        const auto& operand = pool_operands_[std::size_t(pool_layers_[std::size_t(layer)][std::size_t(plane)])];
        pool_fields_[std::size_t(operand.gid)]->file_source.read(*pool_input_, std::size_t(expert) * std::size_t(operand.stride),
                                                                  {destination, std::size_t(operand.stride)});
        if (operand.tile_bytes) {   // the same permutation as repack_plane (kernels/cuda/linear/pquant/materialize.cu)
            constexpr int Interleave = 16;
            const auto row_bytes = std::size_t(operand.row_bytes);
            const auto tile_bytes = std::size_t(operand.tile_bytes);
            const auto count = Interleave * row_bytes;
            std::vector<std::uint8_t> panel(count);
            auto* bytes = reinterpret_cast<std::uint8_t*>(destination);
            for (long long block = 0; block < operand.rows / Interleave; ++block, bytes += count) {
                std::copy_n(bytes, count, panel.begin());
                for (std::size_t offset = 0, section = 0; offset < count; offset += tile_bytes, ++section) {
                    const auto source = (section % Interleave) * row_bytes + (section / Interleave) * tile_bytes;
                    std::copy_n(panel.data() + source, std::min(tile_bytes, count - offset), bytes + offset);
                }
            }
        }
    }, 8);
    std::vector<std::byte*> bases;
    if (prepared_experts_) {
        const auto& backing = prepared_experts_->allocate_blocks(block, per_chunk, blocks, 0);
        for (const auto& rows : backing) {
            pool_registrations_.emplace_back(ConstMemorySpan{rows->data, rows->bytes, Device::cpu()}, device_);
            bases.push_back(static_cast<std::byte*>(rows->data));
            host_bytes_ += rows->bytes;
        }
    } else for (unsigned made = 0; made < blocks; made += per_chunk) {
        pool_chunks_.emplace_back(std::size_t(std::min(per_chunk, blocks - made)) * block);
        bases.push_back(static_cast<std::byte*>(pool_chunks_.back().data()));
        host_bytes_ += pool_chunks_.back().size();
    }
    pool_stage_ = PinnedHostBuffer(staging);
    host_bytes_ += pool_stage_.size();
    store_->set_memory(std::move(bases), blocks);
    pool_stats_.blocks = blocks;
    // Decision D3: before the first ranking RAM holds the experts of lowest id, an even share per layer.
    std::vector<std::vector<int>> kept(static_cast<std::size_t>(layers));
    int eligible = 0;
    for (int layer = 0; layer < layers; ++layer) eligible += !pool_layers_[std::size_t(layer)].empty();
    const int share = std::min<int>(experts, int(blocks / std::max(eligible, 1)));
    for (int layer = 0; layer < layers; ++layer)
        if (!pool_layers_[std::size_t(layer)].empty())
            for (int e = 0; e < share; ++e) kept[std::size_t(layer)].push_back(e);
    const auto start = std::chrono::steady_clock::now();
    pool_stats_.file_bytes += store_->repack(kept);
    pool_stats_.fill_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    sync_pool_pointers();
    report(diagnostics_, LogLevel::Info, "Expert store: %u RAM blocks of %.2f MiB (%.2f GiB), prior %d experts per layer, %.0f ms\n",
           blocks, block / 1048576., double(blocks) * block / 1073741824., share, pool_stats_.fill_ms);
}

void ExpertResidency::sync_pool_pointers() {
    const int experts = expert_slot_count_;
    auto* device_view = static_cast<const unsigned char**>(pool_ptrs_.data());
    for (const auto& plane : pool_operands_)
        for (int e = 0; e < experts; ++e) {
            const auto at = store_->location(plane.layer, plane.plane, e);
            const auto index = std::size_t(plane.gid) * std::size_t(experts) + std::size_t(e);
            cpu_ptrs_[index] = reinterpret_cast<const unsigned char*>(store_->pointer(plane.layer, plane.plane, e));
            device_view[index] = !cpu_ptrs_[index] || pool_registrations_.empty() ? cpu_ptrs_[index] :
                static_cast<const unsigned char*>(pool_registrations_.at(at.chunk).view().device_address) + at.offset;
        }
    cpu_overrides_.clear();
}

static void upload_expert_batch(std::vector<void*>& destinations, std::vector<const void*>& sources,
                                std::vector<std::size_t>& sizes, cudaStream_t stream) {
#if CUDART_VERSION >= 13000
    cudaMemcpyAttributes attributes{};
    // cudaMemcpyFlagPreferOverlapWithCompute slowed these copies beside the layers' kernels: 17,149 against 18,584 prompt tok/s on a 4090.
    attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    std::size_t first = 0;
    CUDA_CHECK(cudaMemcpyBatchAsync(destinations.data(), sources.data(), sizes.data(), sizes.size(),
                                    &attributes, &first, 1, stream));
#else
    for (std::size_t i = 0; i < sizes.size(); ++i)
        CUDA_CHECK(cudaMemcpyAsync(destinations[i], sources[i], sizes[i], cudaMemcpyHostToDevice, stream));
#endif
}

// Read the given (layer, plane, expert) planes from the model file (or their RAM blocks) into device memory.
std::size_t ExpertResidency::pool_flush(std::vector<PoolCopy>& copies, cudaStream_t stream,
                                       [[maybe_unused]] bool batch_upload) const {
    if (copies.empty()) return 0;
#if CUDART_VERSION >= 13000
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (batch_upload) CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    std::vector<void*> destinations;
    std::vector<const void*> sources;
    std::vector<std::size_t> sizes;
#endif
    auto* staging = static_cast<std::byte*>(const_cast<void*>(pool_stage_.data()));
    const std::size_t capacity = pool_stage_.size() / 2;
    unsigned half = 0;
    std::size_t batches = 0;
    for (std::size_t first = 0; first < copies.size();) {
        auto* batch = staging + half * capacity;
        std::vector<shifter_native::host::PlaneRead> reads;
        std::size_t used = 0, last = first;
        for (; last < copies.size(); ++last) {
            const auto& copy = copies[last];
            const auto stride = store_->plane(copy.layer, copy.plane).stride;
            if (stride > capacity) throw std::invalid_argument("an expert plane exceeds CUDA file staging");
            if (used + stride > capacity) break;
            reads.push_back({copy.layer, copy.plane, copy.expert, batch + used});
            used += (stride + 255) / 256 * 256;
        }
        try {
            pool_stats_.file_bytes += store_->read_planes(reads);
        } catch (...) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            throw;
        }
#if CUDART_VERSION >= 13000
        if (batch_upload && capture == cudaStreamCaptureStatusNone && last - first > 1) {
            destinations.clear();
            sources.clear();
            sizes.clear();
            for (std::size_t i = first; i < last; ++i) {
                destinations.push_back(copies[i].destination);
                sources.push_back(reads[i - first].destination);
                sizes.push_back(store_->plane(copies[i].layer, copies[i].plane).stride);
            }
            try {
                upload_expert_batch(destinations, sources, sizes, stream);
            } catch (...) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                throw;
            }
            ++batches;
        } else
#endif
        {
            for (std::size_t i = first; i < last; ++i) {
                const auto stride = store_->plane(copies[i].layer, copies[i].plane).stride;
                CUDA_CHECK(cudaMemcpyAsync(copies[i].destination, reads[i - first].destination,
                                           stride, cudaMemcpyHostToDevice, stream));
            }
            batches += last - first;
        }
        pool_stats_.file_experts += last - first;
        first = last;
        // Fill the other half while the GPU reads this one. Both must be free before reuse.
        if (half == 1 || first == copies.size()) CUDA_CHECK(cudaStreamSynchronize(stream));
        half ^= 1;
    }
    copies.clear();
    return batches;
}

std::vector<ExpertResidency::PoolCopy> ExpertResidency::prefill_file_copies(
    int layer, std::span<const experts::prefill::Place> places) const {
    std::vector<PoolCopy> copies;
    const auto& table = stage_host_[std::size_t(layer)];
    for (int expert = 0; expert < int(places.size()); ++expert) {
        if (places[expert].source != experts::prefill::Source::file) continue;
        for (int p = 0; p < table.planes; ++p) {
            const auto& plane = table.plane[p];
            // Stage and pooled plane orders differ. The mapped view identifies the plane.
            for (const int gid : pool_layers_[std::size_t(layer)])
                if (pool_table(gid) == plane.host_of)
                    copies.push_back({layer, pool_operands_[std::size_t(gid)].plane, expert,
                                      plane.view + std::size_t(expert) * std::size_t(plane.per_expert)});
        }
    }
    return copies;
}

bool ExpertResidency::stage_predicted_prefill(int layer, const cuda_slots::ExpertSelection& predicted,
                                             cudaStream_t stream) const {
    if (!prefill_layer_ram_covered(layer)) return false;
    if (staging_loan_.lent) throw std::logic_error("the expert staging area is lent to the slots");
    if (stage_layer_dma(layer, stream, &predicted)) return true;
    CUDA_CHECK(cuda_slots::stage_prefill_prediction(expert_slots(), stage_tables(), layer,
                                                   expert_slot_count_, predicted, stream));
    return true;
}

void ExpertResidency::read_slot_directory(cudaStream_t stream) const {
    // A bounded RAM store can plan only from the policy's directory: an expert may be in the file alone.
    if (host_driver_.filled() || !stages_beside_compute()) return;
    CUDA_CHECK(cudaStreamSynchronize(stream));
    slot_directory_.resize(expert_slot_map_.size() / sizeof(int));
    expert_slot_map_.copy_to_host(slot_directory_.data(), expert_slot_map_.size());
}

std::size_t ExpertResidency::missing_expert_bytes() const {
    if (!slot_directory_known()) return 0;
    const auto* slots = host_driver_.filled() ? static_cast<const int*>(host_forward_.data()) : slot_directory_.data();
    std::size_t bytes = 0;
    for (std::size_t layer = 0; layer < stage_host_.size() && layer < expert_slot_eligible_.size(); ++layer) {
        if (!expert_slot_eligible_[layer]) continue;
        std::size_t expert = 0;
        for (int p = 0; p < stage_host_[layer].planes; ++p) expert += std::size_t(stage_host_[layer].plane[p].per_expert);
        const auto* row = slots + layer * expert_slot_count_;
        bytes += expert * std::size_t(std::count_if(row, row + expert_slot_count_, [](int slot) { return slot < 0; }));
    }
    return bytes;
}

bool ExpertResidency::stage_layer_dma(int layer, cudaStream_t stream, const cuda_slots::ExpertSelection* predicted) const {
    if (!slot_directory_known() || layer >= int(expert_slot_eligible_.size()) || !expert_slot_eligible_[layer]) return false;
    const auto& table = stage_host_[std::size_t(layer)];
    // An expert's bytes: a block of the bounded pool, or its place in the pinned copy of the whole plane.
    if (std::any_of(table.plane, table.plane + table.planes, [](const auto& plane) { return !plane.host_of && !plane.host; }))
        return false;
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) return false;

    const auto* slots = (host_driver_.filled() ? static_cast<const int*>(host_forward_.data()) : slot_directory_.data()) +
                        std::size_t(layer) * expert_slot_count_;
    namespace prefill = shifter_native::experts::prefill;
    std::vector<prefill::Place> places(expert_slot_count_);
    prefill::plan_layer(places, [&](int expert) { return slots[expert]; },
                        [&](int expert) { return pooled() ? store_->block(layer, expert) : expert; });
    std::vector<int> misses;
    for (int expert = 0; expert < expert_slot_count_; ++expert) {
        if (places[expert].source == prefill::Source::device) continue;
        if (predicted && !((*predicted)[expert / 32] & (1u << (expert % 32)))) continue;
        if (places[expert].source == prefill::Source::file) return false;
        misses.push_back(expert);
    }
    if (misses.empty()) {
        if (prefill_traffic_.enabled()) prefill_traffic_.record(layer, places, {});
        return true;
    }
    const auto capacity = misses.size() * table.planes;
    std::vector<void*> destinations;
    std::vector<const void*> sources;
    std::vector<std::size_t> sizes;
    destinations.reserve(capacity);
    sources.reserve(capacity);
    sizes.reserve(capacity);
    std::size_t bytes = 0;
    for (int p = 0; p < table.planes; ++p) {
        const auto& plane = table.plane[p];
        const auto stride = std::size_t(plane.per_expert);
        for (const int expert : misses) {
            const auto* source = plane.host_of ? plane.host_of[expert] : plane.host + std::size_t(expert) * stride;
            if (!source) return false;
            auto* target = plane.view + std::size_t(expert) * stride;
            bytes += stride;
            // Neighbours in RAM and in the view are one copy.
            if (!sizes.empty() && static_cast<const unsigned char*>(sources.back()) + sizes.back() == source &&
                static_cast<unsigned char*>(destinations.back()) + sizes.back() == target) {
                sizes.back() += stride;
                continue;
            }
            destinations.push_back(target);
            sources.push_back(source);
            sizes.push_back(stride);
        }
    }
    upload_expert_batch(destinations, sources, sizes, stream);
    dma_stage_bytes_ += bytes;
    if (prefill_traffic_.enabled())
        prefill_traffic_.record(layer, places, {bytes, 0, 0, 1, sizes.size(), 0});
    return true;
}

// A wide step's bank: the stage_slot_layer kernel has copied every expert that has a RAM block and no slot; the
// experts only the file holds (and no slot) are read here, so the layer's view is complete.
void ExpertResidency::stage_layer_pooled(int layer, cudaStream_t stream) const {
    // The shared policy swaps only RAM-backed experts, so a covered fill stays covered.
    // The staging kernel resolves device and RAM places without a host directory read.
    if (host_driver_.filled() && pool_covered_) return;
    const int experts = expert_slot_count_;
    bool missing = false;
    for (int e = 0; e < experts && !missing; ++e) missing = !store_->in_ram(layer, e);
    if (!missing) return;
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) throw std::logic_error("an expert read from the file cannot be captured in a graph");
    std::vector<int> snapshot;
    const int* slots;
    if (host_driver_.filled()) {
        // Uploads and readers follow the same publish dependency as DMA.
        // The published host directory can resolve file reads while the
        // stream is still gathering the RAM-backed weights.
        slots = static_cast<const int*>(host_forward_.data()) + std::size_t(layer) * experts;
    } else {
        snapshot.resize(experts);
        CUDA_CHECK(cudaMemcpyAsync(snapshot.data(), expert_slot_map(layer), snapshot.size() * sizeof(int),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        slots = snapshot.data();
    }
    namespace prefill = shifter_native::experts::prefill;
    std::vector<prefill::Place> places(experts);
    prefill::plan_layer(places, [&](int expert) { return slots[expert]; },
                        [&](int expert) { return store_->block(layer, expert); });
    auto copies = prefill_file_copies(layer, places);
    const auto count = copies.size();
    const auto before = pool_stats_.file_bytes;
    const auto batches = pool_flush(copies, stream, true);
    if (prefill_traffic_.enabled()) {
        const auto& table = stage_host_[std::size_t(layer)];
        std::uint64_t bytes_per_expert = 0;
        for (int p = 0; p < table.planes; ++p) bytes_per_expert += table.plane[p].per_expert;
        const auto ram_experts = std::count_if(places.begin(), places.end(), [](const auto& place) {
            return place.source == prefill::Source::ram;
        });
        prefill_traffic_.record(layer, places, {ram_experts * bytes_per_expert, 0,
            pool_stats_.file_bytes - before, batches, count, 1});
    }
}

ExpertResidency::HostTable ExpertResidency::cpu_table(const BankField& field) const {
    const auto found = pool_plane_.find(&field.tiered);
    if (found == pool_plane_.end()) return {};
    return {cpu_ptrs_.data() + std::size_t(found->second) * std::size_t(expert_slot_count_), pool_operands_[std::size_t(found->second)].stride};
}

void ExpertResidency::prepare_cpu_experts(const Bank& gate, const Bank& down, const std::int32_t* routes, unsigned mask) {
    const int experts = expert_slot_count_;
    for (const auto& [gid, expert] : cpu_overrides_) cpu_ptrs_[std::size_t(gid) * std::size_t(experts) + std::size_t(expert)] = nullptr;
    cpu_overrides_.clear();
    cpu_scratch_.clear();
    std::vector<shifter_native::host::PlaneRead> reads;
    for (unsigned path = 0; path < unsigned(paths_); ++path) {
        if (!(mask >> path & 1u)) continue;
        const int expert = routes[path];
        if (expert < 0 || expert >= experts) continue;
        for (const Bank* bank : {&gate, &down})
            for (const auto& [name, field] : bank->fields) {
                const auto found = pool_plane_.find(&field.tiered);
                if (found == pool_plane_.end()) continue;
                const int gid = found->second;
                auto& entry = cpu_ptrs_[std::size_t(gid) * std::size_t(experts) + std::size_t(expert)];
                if (entry) continue;
                const auto& plane = pool_operands_[std::size_t(gid)];
                auto& copy = cpu_scratch_[{gid, expert}];
                copy.resize(std::size_t(plane.stride));
                reads.push_back({plane.layer, plane.plane, expert, reinterpret_cast<std::byte*>(copy.data())});
                entry = copy.data();
                cpu_overrides_.emplace_back(gid, expert);
            }
    }
    if (!reads.empty()) {
        pool_stats_.file_bytes += store_->read_planes(reads);
        pool_stats_.file_experts += reads.size();
    }
}

} // namespace shifter_native::cuda_experts
