#include "shifter/recipes/shifter/qwen4_moe/native/load/weights.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/file_expert_slots.h"

#include <algorithm>
#include <chrono>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace shifter_native::models::qwen4_moe {
namespace {
// Adaptive expert slots decay reuse by 0.85 per invocation and allow at most 96 promotions per
// layer over the clock window. Trace replay confirmed these settings.
constexpr cuda_slots::SlotPolicy kExpertSlotPolicy{0.85f, 96};
} // namespace

void ExpertResidency::prepare_cold_cache(std::size_t budget, int experts, bool automatic) {
    if (!budget || tiered_.empty()) return;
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

std::size_t ExpertResidency::staging_floor() const {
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
    if (const auto error = cudaDeviceSynchronize(); error != cudaSuccess)
        throw std::runtime_error(std::string("expert placement ordering: ") + cudaGetErrorString(error));
    for (const auto& plane : tiered_)
        for (std::size_t c = 0; c < plane.buffer->chunks(); ++c) plane.buffer->unstage(c);
    for (auto& window : pool_windows_) window.clear();
    for (auto& window : source_windows_) window.clear();
    pools_ = {};
    for (std::size_t i = resident; i < order.size(); ++i) tiered_[order[i].plane].buffer->place(order[i].chunk, false);
    std::size_t placed = 0;
    for (std::size_t i = 0; i < resident; ++i) {
        if (!tiered_[order[i].plane].buffer->place(order[i].chunk, true)) break;
        placed += TieredBuffer::kChunk;
    }
    stage(experts);
    return placed + staging_bytes();
}

void ExpertResidency::prepare_expert_slots(std::span<const std::array<Bank*, 2>> banks, int experts, bool adaptive) {
    const int layers = int(banks.size());
    const bool file = experts_file_backed();
    if ((!experts_tiered() && !file) || draft_experts_tiered() || experts < 1 || experts > slots::kMaxFileSlotExperts) return;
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
            throw std::invalid_argument("misaligned Qwen4 expert slot operand");
        const int index = field.tiered ? staging_plane.at(&field.tiered) : -1;
        const auto* source = field.tiered ? field.tiered.host_view() : field.data();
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
        const ExpertSlotPlane operand{static_cast<const unsigned char*>(source),
            static_cast<unsigned char*>(storage.data.data()), static_cast<long long>(stride), index};
        table.planes[table.plane_count++] = operand;
        return operand;
    };
    for (int layer = 0; layer < layers; ++layer) {
        auto& gate = *banks[layer][0];
        auto& down = *banks[layer][1];
        const auto eligible = [experts, file](const Bank& bank) {
            return bank.packed && !bank.host_resident && bool(bank.row_file) == file && !bank.joined_codes &&
                bank.shape.size() == 3 && bank.shape[0] == experts &&
                bank.rows % experts == 0 && (!bank.tile_columns || (bank.rows / experts) % 16 == 0);
        };
        if (!eligible(gate) || !eligible(down)) continue;
        expert_slot_eligible_[layer] = true;
        for (int side = 0; side < 2; ++side) {
            auto& bank = side ? down : gate;
            const auto code_field = ops::codebook_encoding(bank.encoding) ? "fields" : "q";
            auto& table = tables[layer];
            const auto codes = add_operand(table, bank, bank.fields.at(code_field), layer);
            const auto groups = bank.fields.contains("r")
                ? add_operand(table, bank, bank.fields.at("r"), layer) : ExpertSlotPlane{};
            const auto scales = add_operand(table, bank, bank.fields.at("co"), layer);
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
    expert_slot_reverse_ = DeviceBuffer(device_, keys * sizeof(int));
    expert_slot_stamps_ = DeviceBuffer(device_, keys * sizeof(unsigned));
    expert_slot_clock_ = DeviceBuffer(device_, layers * 3 * sizeof(unsigned));
    expert_slot_heat_ = DeviceBuffer(device_, keys * sizeof(float));
    expert_slot_heat_epochs_ = DeviceBuffer(device_, keys * sizeof(unsigned));
    expert_slot_jobs_ = DeviceBuffer(device_, layers * (2 * experts + 1) * sizeof(int));
    expert_slot_stats_ = DeviceBuffer(device_, 4 * sizeof(unsigned long long));
    expert_slot_quota_device_ = DeviceBuffer(device_, sizeof(int));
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
        table.quota = static_cast<const int*>(expert_slot_quota_device_.data());
        table.jobs = static_cast<int*>(expert_slot_jobs_.data()) + layer * (2 * experts + 1);
        table.stats = static_cast<unsigned long long*>(expert_slot_stats_.data());
        views[2 * layer].slots = views[2 * layer + 1].slots = table.slot_of_expert;
    }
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
    const auto keys = std::size_t(expert_slot_layers_) * expert_slot_count_;
    std::vector<int> forward(keys, -1), reverse(keys, -1);
    std::vector<int> order(expert_slot_count_);
    for (int layer = 0; layer < expert_slot_layers_; ++layer) {
        if (!expert_slot_eligible_[layer]) continue;
        const int base = layer * expert_slot_count_;
        std::iota(order.begin(), order.end(), 0);
        if (heat.size() == keys)
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return heat[base + a] > heat[base + b]; });
        for (int slot = 0; slot < expert_slot_quota_; ++slot) {
            reverse[base + slot] = order[slot];
            forward[base + order[slot]] = slot;
        }
    }
    expert_slot_reverse_.copy_from_host(reverse.data(), expert_slot_reverse_.size());
    expert_slot_map_.copy_from_host(forward.data(), expert_slot_map_.size());
    CUDA_CHECK(seed_slot_layers(expert_slots(), stage_tables(), expert_slot_layers_, expert_slot_quota_, stream));
}

std::size_t ExpertResidency::resize_expert_slots(std::size_t budget) {
    const bool file = file_expert_slots();
    if (!file && !stage_tables_.size()) stage(expert_slot_count_);
    const auto staging = file ? 0 : staging_bytes();
    const auto physical = [&](int quota) {
        std::size_t bytes = staging;
        for (const auto& plane : expert_slot_planes_) bytes += plane.data.mapped_bytes_for(quota * plane.stride);
        return bytes;
    };
    int lo = 0, hi = expert_slot_count_;
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (physical(mid) <= budget) lo = mid;
        else hi = mid - 1;
    }
    if (lo != expert_slot_quota_) {
        CUDA_CHECK(cudaDeviceSynchronize());
        if (file && lo < expert_slot_quota_) {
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
        } else if (lo < expert_slot_quota_) {
            std::vector<int> forward(expert_slot_layers_ * expert_slot_count_), reverse(forward.size());
            std::vector<unsigned> stamps(forward.size());
            expert_slot_map_.copy_to_host(forward.data(), expert_slot_map_.size());
            expert_slot_reverse_.copy_to_host(reverse.data(), expert_slot_reverse_.size());
            expert_slot_stamps_.copy_to_host(stamps.data(), expert_slot_stamps_.size());
            for (int layer = 0; layer < expert_slot_layers_; ++layer) {
                const int offset = layer * expert_slot_count_;
                std::vector<int> order(expert_slot_quota_);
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
                for (int slot = lo; slot < expert_slot_quota_; ++slot) {
                    const int key = std::exchange(reverse[offset + slot], -1);
                    if (key >= 0) forward[offset + key] = -3;
                }
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            expert_slot_map_.copy_from_host(forward.data(), expert_slot_map_.size());
            expert_slot_reverse_.copy_from_host(reverse.data(), expert_slot_reverse_.size());
            expert_slot_stamps_.copy_from_host(stamps.data(), expert_slot_stamps_.size());
        }
        for (auto& plane : expert_slot_planes_) {
            plane.data.ensure(lo * plane.stride, nullptr);
            plane.data.trim(lo * plane.stride);
        }
        device_bytes_ = device_bytes_ - physical(expert_slot_quota_) + physical(lo);
        expert_slot_quota_ = lo;
        if (!file) expert_slot_quota_device_.copy_from_host(&lo, sizeof(lo));
        report(diagnostics_, LogLevel::Info, "Qwen4 offload: %d %sexpert slots per layer, %.2f GiB%s\n",
                     lo, file ? "file-backed " : "", physical(lo) / 1073741824.,
                     file ? " of cache backing" : " including wide staging");
    }
    return physical(lo);
}

std::array<unsigned long long, 4> ExpertResidency::expert_slot_statistics(bool reset) {
    std::array<unsigned long long, 4> stats{};
    if (expert_slot_stats_.size()) {
        expert_slot_stats_.copy_to_host(stats.data(), sizeof(stats));
        if (reset) expert_slot_stats_.fill(0);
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
            if (populated == expert_slot_quota_ && populated) cold += rank[layer] * least;
            if (populated == expert_slot_quota_ && expert_slot_quota_ < experts) hot += rank[layer] * greatest;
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
            source_windows_[layer].map(used++, buffer->host_handle(c));
        }
        residency_[index].copy_from_host(resident.data(), resident.size());
    }
    // The tables' addresses are fixed; only each layer's host chunk count changes.
    std::vector<StageLayer> tables(layers);
    stage_tables_.copy_to_host(tables.data(), tables.size() * sizeof(StageLayer));
    for (int l = 0; l < layers; ++l) tables[l].host_chunks = int(staged_chunks_[l]);
    stage_tables_.copy_from_host(tables.data(), tables.size() * sizeof(StageLayer));
    if (cold_keys_.size()) cold_keys_.fill(0xff);
    // A layer with no host chunk still maps its first source slot (see the pools above).
    for (const auto& [buffer, layer] : tiered_)
        if (!staged_chunks_[layer] && buffer->chunks()) source_windows_[layer].map(0, buffer->host_handle(0));
}

void ExpertResidency::stage_layer(int layer, cudaStream_t stream) const {
    if (!layer_staged(layer)) return;
    if (layer < int(expert_slot_eligible_.size()) && expert_slot_eligible_[layer]) {
        CUDA_CHECK(stage_slot_layer(expert_slots(), stage_tables(), layer, expert_slot_count_, stream));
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

} // namespace shifter_native::models::qwen4_moe
