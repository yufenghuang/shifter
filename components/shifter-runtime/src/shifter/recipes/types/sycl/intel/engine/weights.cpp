#include "shifter/regions/shared/experts/parallel/decode_offload.h"
#include "shifter/recipes/shared/native/common/expert_worker.h"
#include "shifter/regions/shared/experts/cpu/worker.h"
#include "shifter/regions/shared/experts/parallel/region.h"
#include "shifter/recipes/shared/native/common/draft_policy.h"
#include "shifter/recipes/shared/native/common/expert_admission.h"
#include "shifter/recipes/shared/native/common/expert_flags.h"
#include "shifter/recipes/shared/native/common/kernel_runs.h"
#include "shifter/recipes/shared/native/common/residency_driver.h"
#include "shifter/recipes/shared/native/common/region_bindings.h"
#include "shifter/recipes/shared/native/common/resize_bindings.h"
#include "shifter/recipes/shared/native/common/host_store.h"
#include "shifter/recipes/shared/native/common/hashed_tables.h"
#include "shifter/recipes/shared/native/common/miss_assignment.h"
#ifdef __linux__
#include <sys/prctl.h>
#include <sys/syscall.h>
#if __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#define SHIFTER_HAVE_IO_URING 1
#endif
#endif
#include "shifter/native/host/draft_tree.h"
#include "shifter/native/host/host_bytes.h"
#include "shifter/native/host/staged_download.h"
#include "shifter/native/host/host_budget_binding.h"

#include "attention.h"
#include "engram.h"
#include "host_tables.h"
#include "recurrent.h"
#include "sparse_index.h"
#include "expert_store_glue.h"
#include "shifter/recipes/types/sycl/intel/expert_lanes.h"
#include "shifter/recipes/types/sycl/intel/kernels/moefuse_down_form.h"
#include "shifter/recipes/types/sycl/intel/native/pass/gdn_state.h"
#include "shifter/recipes/types/sycl/intel/native/pass/collect.h"
#include "shifter/recipes/shifter/qwen4_moe/sycl_native/execution/verify_gate.h"
#include "shifter/recipes/types/sycl/intel/packed_rows.h"
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "shifter/native/host/sycl_overrides.h"
#include "shifter/recipes/shared/native/common/cpu_decode.h"
#include "shifter/recipes/shared/native/common/expert_team.h"
#include "shifter/recipes/shared/native/common/parallel_expert_rows.h"
#include "shifter/recipes/shared/native/common/slot_directory.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <array>
#include <bit>
#include <cmath>
#include <deque>
#include <cstdlib>
#include <cstring>
#include <set>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <map>
#include <random>
#include <memory>
#include <numeric>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <functional>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace py = pybind11;

namespace pybind11::detail {
template<> struct type_caster<std::span<const float>> {
    PYBIND11_TYPE_CASTER(std::span<const float>, const_name("array_like[float32]"));

    bool load(handle source, bool convert) {
        if (!convert && !py::isinstance<Array>(source)) return false;
        backing = Array::ensure(source);
        if (!backing) return false;
        value = {backing.data(), static_cast<size_t>(backing.size())};
        return true;
    }

private:
    using Array = py::array_t<float, py::array::c_style | py::array::forcecast>;
    Array backing;
};

template<> struct type_caster<shifter_sycl::engine::FloatOutput> {
    PYBIND11_TYPE_CASTER(shifter_sycl::engine::FloatOutput, const_name("numpy.ndarray[float32]"));

    static handle cast(shifter_sycl::engine::FloatOutput source, return_value_policy, handle) {
        auto buffer = std::make_unique<std::vector<float>>(std::move(source.values));
        auto* address = buffer.get();
        py::capsule lifetime(address, [](void* object) { delete static_cast<std::vector<float>*>(object); });
        buffer.release();
        return py::array_t<float>(address->size(), address->data(), lifetime).release();
    }
};
} // namespace pybind11::detail

namespace shifter_sycl::engine {

class WeightStore {
public:
    // The store as the owner of its regions (region_bindings.h).
    std::shared_ptr<shifter_native::RegionLedger> regions;
    shifter_native::RegionLedger::Owner owner() const { return &device_; }
    uint64_t counted_bytes() const { return device_.buffer_budget ? device_.buffer_budget->live : regions->held_by(owner()); }
    // What a region may still take now, and the same bytes on its books: for memory that a library beside the store allocates.
    uint64_t region_room(const std::string& name) const { return device_.accounts().room(region_named(name)); }
    std::shared_ptr<shifter_native::RegionCharge> charge_region(const std::string& name, uint64_t bytes) const {
        return std::make_shared<shifter_native::RegionCharge>(device_.accounts(), region_named(name), bytes);
    }
    shifter_native::RegionLedger::Id region_named(const std::string& name) const {
        const auto id = regions->find(owner(), name);
        if (!id) throw std::invalid_argument("no memory region " + name);
        return id;
    }

    ~WeightStore() {
        mailbox_stop_.store(true);
        if (residency_copy_pending_) device_.gpu->wait_idle();
    }
    WeightStore(const std::string& path, const std::vector<Extent>& extents,
                const std::string& uuid, bool verify, const std::set<size_t>& host_indices,
                uint64_t budget_bytes, const std::set<size_t>& unplaced = {},
                std::shared_ptr<shifter_native::SharedHostBudget> host_budget = {},
                std::shared_ptr<shifter_native::SharedByteBudget> device_ledger = {}) {
        path_ = path;
        device_.host_budget = std::move(host_budget);
        device_.device_ledger = std::move(device_ledger);
        if (budget_bytes) device_.buffer_budget = std::make_shared<DeviceBufferBudget>(DeviceBufferBudget{budget_bytes});
        device_.open_regions();
        regions = device_.region_ledger;
        extents_ = extents;
        if (!host_indices.empty() && *host_indices.rbegin() >= extents.size())
            throw std::invalid_argument("host weight index is outside the weight plan");
        device_.open(uuid);
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) throw std::runtime_error("cannot open Qwen4 weights");
        const auto end = file.tellg();
        if (end < 0 || extents.empty()) throw std::runtime_error("empty or unreadable weight plan");
        const auto file_size = static_cast<uint64_t>(end);
        uint64_t last_end = 0;
        for (auto [offset, bytes] : extents) {
            if (!bytes || offset < last_end || offset > file_size || bytes > file_size - offset)
                throw std::runtime_error("invalid or overlapping weight extent");
            last_end = offset + bytes;
        }

        constexpr uint64_t staging_bytes = 64 << 20;
        constexpr uint64_t preferred_slab = 256 << 20;
        // Wide loads (16-byte rows of the dense GEMMs) need 16-byte aligned tensor bases; 256 keeps cache lines whole.
        // Tensors whose row stride is a multiple of 4096 B stream 16-37% slower when their base is 256 mod 512 (measured on the
        // R9700: DRAM channel mapping), so bases are 4096-aligned (+2.4 MB of padding in total).
        const auto alignment = std::max<uint64_t>(
            4096,
            operand_alignment);
        struct Slab { uint64_t bytes; bool host; };
        std::vector<Slab> slabs;
        for (size_t i = 0; i < extents.size(); ++i) {
            const auto [offset, bytes] = extents[i];
            const bool host = host_indices.contains(i);
            const auto physical_bytes = aligned(bytes, 4);
            if (unplaced.contains(i)) {             // an expert bank of the RAM-limited store: no slab, read from the file
                binding_.push_back({kUnplaced, 0, bytes});
                payload_bytes_ += bytes;
                continue;
            }
            if (slabs.empty() || slabs.back().host != host ||
                aligned(slabs.back().bytes, alignment) + physical_bytes > preferred_slab)
                slabs.push_back({0, host});
            const auto destination = aligned(slabs.back().bytes, alignment);
            binding_.push_back({slabs.size() - 1, destination, bytes});
            slabs.back().bytes = destination + physical_bytes;
            payload_bytes_ += bytes;
        }
        for (auto [size, host] : slabs) {
            const shifter_native::RegionScope region(device_.regions.weights.id());
            auto buffer = std::make_unique<Buffer>(device_, size, host ? Place::host : Place::card);
            if (host) {
                host_weight_bytes_ += buffer->allocated;
            } else {
                device_bytes_ += buffer->allocated;
            }
            buffers_.push_back(std::move(buffer));
        }

        Buffer staging(device_, staging_bytes, Place::host);
        staging_bytes_ = staging.allocated;
        for (size_t i = 0; i < extents.size(); ++i) {
            auto [offset, bytes] = extents[i];
            auto [slab, destination, logical] = binding_[i];
            if (slab == kUnplaced) continue;
            auto gpu = buffers_[slab]->handle;
            file.seekg(static_cast<std::streamoff>(offset));
            if (void* mapped = buffers_[slab]->mapped) {
                auto* data = static_cast<char*>(mapped) + destination;
                if (!file.read(data, bytes)) throw std::runtime_error("truncated Qwen4 host weight payload");
                std::memset(data + bytes, 0, aligned(bytes, 4) - bytes);
                continue;
            }
            for (uint64_t sent = 0; sent < bytes;) {
                const auto size = std::min(staging_bytes, bytes - sent);
                const auto copy_size = aligned(size, 4);
                auto* data = static_cast<char*>(staging.mapped);
                if (!file.read(data, size)) throw std::runtime_error("truncated Qwen4 weight payload during upload");
                std::memset(data + size, 0, copy_size - size);
                device_.copy(staging.handle, gpu, 0, destination + sent, copy_size);
                if (verify && (sent == 0 || sent + size == bytes)) {
                    const uint64_t sample_offset = sent == 0 ? 0 : copy_size - std::min<uint64_t>(16, copy_size);
                    std::array<char, 16> sample{};
                    const auto sample_size = std::min<uint64_t>(16, copy_size);
                    std::memcpy(sample.data(), data + sample_offset, sample_size);
                    device_.copy(gpu, staging.handle, destination + sent + sample_offset, 0, sample_size);
                    if (std::memcmp(sample.data(), data, sample_size) != 0)
                        throw std::runtime_error("weight readback mismatch at file offset " +
                                                 std::to_string(offset + sent + sample_offset));
                    ++checked_ranges_;
                }
                sent += size;
            }
        }
    }

    uint64_t submission_count() const { return device_.queue_submissions; }
    py::dict statistics() const {
        using namespace pybind11::literals;
        const std::lock_guard lock(device_.execution);
        const auto scratch = device_.scratch ? device_.scratch->statistics() : std::array<uint64_t, 3>{};
        return py::dict("device"_a=device_.card().name, "device_uuid"_a=device_.uuid,
                        "device_heap_bytes"_a=device_.card().vram,
                        "device_buffer_limit_bytes"_a=device_.buffer_budget ? device_.buffer_budget->limit : 0,
                        "device_buffer_live_bytes"_a=device_.buffer_budget ? device_.buffer_budget->live : 0,
                        "device_buffer_peak_bytes"_a=device_.buffer_budget ? device_.buffer_budget->peak : 0,
                        "payload_bytes"_a=payload_bytes_, "device_bytes"_a=device_bytes_,
                        "host_weight_bytes"_a=host_weight_bytes_, "cpu_expert_routes"_a=cpu_expert_routes_,
                        "cpu_expert_ms"_a=cpu_expert_ns_ / 1e6,
                        "async_route_checks"_a=route_notifications_,
                        "mailbox_candidates"_a=mailbox_candidates_, "mailbox_requests"_a=mailbox_requests_,
                        "expert_recycled_bytes"_a=expert_recycled_bytes_, "expert_stage_bytes"_a=expert_stage_bytes_, "expert_gpu_hits"_a=expert_gpu_hits_, "expert_cache_upload_bytes"_a=expert_cache_upload_bytes_,
                        "expert_cache_device_bytes"_a=expert_cache_device_bytes_, "store_blocks"_a=store_.pool().blocks(), "store_ram_bytes"_a=store_.ram_bytes, "store_file_bytes"_a=store_.file_bytes, "store_prefetched_bytes"_a=store_.prefetched_bytes,
                        "prefill_ram_bytes"_a=store_.prefill_ram_bytes, "prefill_slot_bytes"_a=store_.prefill_slot_bytes,
                        "prefill_copy_regions"_a=store_.prefill_copy_regions,
                        "queue_submissions"_a=device_.queue_submissions,
                        "store_fill_ms"_a=store_.fill_ns / 1e6, "place_fill_ms"_a=store_.place_ns / 1e6, "store_file_experts"_a=store_.file_experts,
                        "residency_swaps"_a=residency_swaps_, "residency_admissions"_a=residency_admissions_, "residency_returns"_a=residency_returns_, "expert_window_parts"_a=expert_window_parts_, "residency_hits"_a=residency_hits_, "residency_misses"_a=residency_misses_,
                        "peak_staging_bytes"_a=staging_bytes_, "readback_samples"_a=checked_ranges_,
                        "device_buffers"_a=buffers_.size(), "tensors"_a=binding_.size(),
                        "scalar_wave32_decode"_a=true,
                        "portable_int8_rows"_a=8,
                        "portable_fp16_rows"_a=8,
                        "portable_gdn_scan"_a=false,
                        "scratch_cached_bytes"_a=scratch[0], "scratch_device_bytes"_a=device_.scratch ? device_.scratch->device_bytes() : 0, "scratch_allocations"_a=scratch[1], "scratch_reuses"_a=scratch[2],
                        "gpu_ms"_a=0.0, "profiled_submissions"_a=0,
                        "host_wait_ms"_a=device_.host_wait_ns / 1e6, "host_wait_count"_a=device_.host_wait_count);
    }

    const auto& bindings() const { return binding_; }

    // The memory of every slab, for the native prefill, which reads the weights in place. Address 0: a slab in system memory.
    std::vector<MemoryRange> slab_memory() const {
        std::vector<MemoryRange> result;
        for (const auto& buffer : buffers_) result.push_back(buffer->mapped ? MemoryRange{} : memory_of(*buffer));
        return result;
    }

    // One routed layer, keyed by its gate weights tensor, with its plane tensors in store order: where every expert's
    // bytes are for the prefill (source, index per expert: device slot, RAM block, file) and, per plane, the
    // address of the slot buffer (0 without a slot cache) and the host address of every expert's RAM block (0 when absent).
    // D65: what the native prefill needs to know before it copies anything: per expert layer, how many experts the device lacks, and a
    // fingerprint of everything export_expert_layer would report (slot map, RAM blocks, slot buffers), so an unchanged residency is
    // not described again.
    py::tuple residency_summary(const std::vector<std::vector<size_t>>& banks) const {
        py::list missing;
        uint64_t hash = 1469598103934665603ull;
        const auto mix = [&](uint64_t value) { hash ^= value; hash *= 1099511628211ull; };
        for (const auto& planes : banks) {
            const auto key = planes.at(0);
            const int layer = store_.layer_of(key);
            const auto found = expert_slot_caches_.find(key);
            const auto* cache = found != expert_slot_caches_.end() ? &found->second : nullptr;
            unsigned count = 0;
            for (int expert = 0; expert < int(store_.pool().experts()); ++expert) {
                const int slot = cache ? cache->forward[expert] : -1;
                if (slot < 0) ++count;
                mix(uint64_t(slot + 2));
                mix(uint64_t(store_.pool().block(layer, expert) + 2));
            }
            for (const auto tensor : planes) {
                if (cache && cache->planes.contains(tensor)) {
                    const auto& lease = cache->planes.at(tensor);
                    mix(uint64_t(reinterpret_cast<std::uintptr_t>(lease->handle)));
                    mix(uint64_t(lease->allocated));
                }
                mix(uint64_t(reinterpret_cast<std::uintptr_t>(store_.pool().pointer(layer, store_.plane_of(tensor).plane, 0))));
            }
            missing.append(count);
        }
        return py::make_tuple(missing, hash);
    }

    py::dict export_expert_layer(size_t key, const std::vector<size_t>& planes) const {
        py::dict out;
        const int layer = store_.layer_of(key);
        const auto found = expert_slot_caches_.find(key);
        const auto* cache = found != expert_slot_caches_.end() ? &found->second : nullptr;
        py::list places, slot_planes, ram;
        for (const auto& place : store_.prefill_places(layer, cache))
            places.append(py::make_tuple(int(place.source), int(place.index)));
        for (const auto tensor : planes) {
            if (cache && cache->planes.contains(tensor)) {
                slot_planes.append(reinterpret_cast<std::uintptr_t>(cache->planes.at(tensor)->handle));
            } else {
                slot_planes.append(std::uintptr_t(0));
            }
            const auto plane = store_.plane_of(tensor).plane;
            py::list addresses;
            for (int expert = 0; expert < int(store_.pool().experts()); ++expert)
                addresses.append(uint64_t(reinterpret_cast<std::uintptr_t>(store_.pool().pointer(layer, plane, expert))));
            ram.append(addresses);
        }
        out["places"] = places;
        out["slot_planes"] = slot_planes;
        out["ram"] = ram;
        out["lanes"] = cache != nullptr && cache->lanes;   // D72: the slots hold the lane layout (convert on write)
        return out;
    }

    // D67 (SYCL engine, full card): keep the routed expert banks of every layer in the lane layout of the native prefill GEMM.
    void enable_lane_store(bool enabled) {
        const std::lock_guard lock(device_.execution);
        if (enabled && !expert_slot_caches_.empty()) throw std::invalid_argument("the lane expert store must be enabled before the slot banks exist");
        lane_store_ = enabled;
    }

    // Convert one layer's banks now (before the native session reads them); `routed` as for moe_decode. Returns whether the layer is a lane layer.
    bool convert_lane_layer(uint32_t experts, const std::array<PackedOperand, 3>& routed) {
        const std::lock_guard lock(device_.execution);
        auto* fused = moe_fused_kernels();
        return fused && lane_layer(*fused, experts, routed) != nullptr;
    }

    void enable_cpu_offload(bool experts, std::optional<bool> attention) {
        const std::lock_guard lock(device_.execution);
        if (attention.value_or(false)) throw std::invalid_argument("CPU attention is unavailable");
        if (mailbox_enabled_ && experts != cpu_experts_enabled_ && !device_.replay.empty()) {
            // A policy switch makes the old MLP commands obsolete. Reclaim
            // their replay entries before recording the new configuration.
            drain_routes();
            device_.submit();
            ++*device_.buffer_epoch;
            device_.retire_recordings();
            mlp_commands_.clear();
        }
        cpu_experts_enabled_ = experts;
    }

    void prepare_cpu_expert_activations() {
        const std::lock_guard lock(device_.execution);
        if (!cpu_expert_silu_.empty()) return;
        constexpr uint32_t count = 1u << 16;
        std::vector<float> values(count), ones(count, 1.f);
        for (uint32_t i = 0; i < count; ++i) values[i] = shifter_native::cpu_decode::bf16(i);
        const auto input = upload_view(device_, values), unit = upload_view(device_, ones);
        const auto output = scratch_view(device_, count * sizeof(float), true);
        auto& dispatch = packed_kernels();
        const auto x = input.view;
        dispatch.bind({x, x, x, x, unit.view, output.view, x, x, x}, 0);
        Projection geometry{};
        geometry.columns = count;
        geometry.tokens = 1;
        device_.begin();
        dispatch.record(device_.commands, 0, dispatch.swiglu, geometry, count / 128, 1);
        auto result = finish(*output.buffer, count * sizeof(float));
        cpu_expert_silu_ = std::move(result.values);
    }

    void configure_expert_cache(unsigned quota, bool selected_staging, unsigned qsa_pages, unsigned transient) {
        const std::lock_guard lock(device_.execution);
        if (qsa_pages > 4096 || !expert_slot_caches_.empty())
            throw std::invalid_argument("expert cache grant must be configured before allocating slots");
        expert_cache_quota_ = quota;
        transient_slots_ = transient;
        gpu_expert_misses_ = selected_staging;
        if (qsa_pages) throw std::invalid_argument("QSA must remain resident");
    }

    void set_consistent_decode(bool enabled, bool optimized_verifier) {
        const std::lock_guard lock(device_.execution);
        consistent_decode_ = device_.consistent_attention = enabled;
        if (optimized_verifier) {
            const bool enable_fast_path = enabled;
            device_.optimized_verification = enable_fast_path;
            fast_verifier_ = enable_fast_path;
            if (tables_) tables_->enable_queued_verifier_reads(enable_fast_path);
        }
    }

    // Around a verification step of 9 to 32 rows: the decode kernels take it, each weight being read once for all rows.
    void wide_decode(bool on) {
        const std::lock_guard lock(device_.execution);
        device_.wide_decode = on;
    }
    // Which kernels a prompt chunk and a decode step run for resident experts, by the rules the dispatch itself uses. (A whole fresh
    // prompt takes the native prefill instead, when the engine has it.)
    std::array<std::string, 3> moe_paths(const std::array<PackedOperand, 3>& routed,
                                         const std::array<PackedOperand, 3>& shared, uint32_t expert_count) {
        const std::lock_guard lock(device_.execution);
        const bool grouped = grouped_moe_eligible(packed_kernels(), moe_kernels(), routed, shared, expert_count, true);
        const bool fused = moe_fused_eligible(routed, shared, expert_count) && moe_fused_kernels();
        return {grouped ? "grouped matrix" : "general",
                fused ? "fused" : "general", fused ? "fused" : "general"};
    }

    // What was launched, and why not the optimized kernel (kernel_runs.h). Both only read the record: neither waits for a step.
    std::vector<shifter_native::KernelRuns::Row> kernel_runs() const { return runs_.rows(); }
    std::map<std::string, uint64_t> kernel_passes() const { return runs_.passes(); }
    // Before the first window: whether verification passes keep what they read, so that they can run again (GdnState::allow_repeat).
    void set_repeatable_windows(bool on) { device_.repeat_windows = on; }
    // The next pass is a prompt chunk (0), a decode step (1) or a verification (2).
    // Whether the launches from now on may start before their inputs are complete.
    void chain_pause(bool on) {
        const std::lock_guard lock(device_.execution);
        device_.gpu->chain_pause(on);
    }

    // The launches from now on, up to the next one the host waits for, are a verification pass of `rows` rows that may be chained.
    void chain_begin(int rows, const std::string& form) {
        const std::lock_guard lock(device_.execution);       // kick() submits nothing then
        if (device_.recording) throw std::logic_error("a chained pass begins behind a submission");
        device_.gpu->chain_begin(rows, form);
    }

    // Gpu::read_behind_passes for `blocks` blocks of `rows` from a byte offset on; no blocks: none.
    void read_behind_passes(const DeviceRows& rows, uint64_t offset, uint32_t blocks, uint32_t block_bytes) {
        const std::lock_guard lock(device_.execution);
        if (rows.owner != &device_ || offset > rows.buffer->capacity || uint64_t(blocks) * block_bytes > rows.buffer->capacity - offset)
            throw std::invalid_argument("weights to read behind a pass lie outside their rows");
        device_.gpu->read_behind_passes(View{rows.buffer->handle, offset, 0}.as<const std::byte>(), blocks, block_bytes);
    }

    // What the last chained pass was: edges, plan, recorded, void or left. Throws when a lane is still busy.
    std::string chain_ran() {
        const std::lock_guard lock(device_.execution);
        return device_.gpu->chain_ran();
    }

    // Whether a kernel of the last pass missed its input. If so every queue is empty when this returns, and the pass has to be repeated.
    bool chain_missed() {
        const std::lock_guard lock(device_.execution);
        return device_.gpu->chain_missed();
    }

    void begin_pass(uint32_t phase) {
        if (phase > 2) throw std::invalid_argument("invalid pass phase");
        runs_.begin(static_cast<shifter_native::KernelRuns::Phase>(phase));
    }

    std::array<std::string, 3> dense_paths(const PackedOperand& operand) {
        const std::lock_guard lock(device_.execution);
        const auto prefill = parameters(operand, 2048);
        const auto narrow = [&](uint32_t tokens) {
            const auto params = parameters(operand, tokens);
            const auto& dispatch = packed_kernels();
            return dense_decode_kernel(dispatch, params).kernel || one_row_format_kernel(dispatch, params) ? "format kernel" :
                   operand.bits == 8 || operand.bits == 16 ? "narrow" : "general";
        };
        return {use_int8_gemm(prefill) ? "int8 matrix" : use_f16_gemm(prefill) ? "fp16 matrix" : "general",
                narrow(1), narrow(4)};
    }

    std::array<std::string, 3> hyperconnection_paths(uint32_t streams, const PackedOperand& down,
                                                     const PackedOperand& up, const std::optional<PackedOperand>& injection) {
        const std::lock_guard lock(device_.execution);
        const char* const decode = hc_decode_eligible(hc_format(streams, down, up, injection)) && injection && hc_fused_kernels() ? "fused" : "separate kernels";
        auto& packed = packed_kernels();
        const bool matrix = use_int8_gemm(parameters(down, 2048)) &&
            ((up.bits == 8 && packed.find("hc_up_mix_m8")) || expands_hc_up(packed, parameters(up, 2048)));
        return {matrix || (use_f16_gemm(parameters(down, 2048)) && use_f16_gemm(parameters(up, 2048)))
                    ? "separate matrix kernels" : "general",
                decode, decode};
    }

    uint32_t decode_rows() const { return device_.wide_decode ? 32 : 8; }

    // The host's CPU thread team for the CPU expert worker (from the profile).
    void configure_expert_team(const std::string& cores, bool warm, int active_us) {
        const std::lock_guard lock(device_.execution);
        cpu_worker_.configure_team(cores, warm, active_us);
    }

    void configure_expert_assignment(unsigned stage_us, unsigned cpu_us, unsigned cpu_lanes, unsigned overlap_us) {
        const shifter_native::assignment::Calibration cost{stage_us, cpu_us, std::max(1u, cpu_lanes), overlap_us};
        miss_rule_.configure(cost, 8);      // the routed kernels take eight experts a token
        mailbox_cpu_misses_ = shifter_native::assignment::decode_cpu_visits(cost, 1, 8);
    }

    // The miss assignment is the calibrated cost model (assignment_cost.h), not a per-primary threshold.
    void configure_expert_offloading(unsigned stage_us, unsigned cpu_us, unsigned cpu_lanes, unsigned overlap_us) {
        configure_expert_assignment(stage_us, cpu_us, cpu_lanes, overlap_us);
    }

    // The shared placement policy replaces the per-layer promotion rule. `keys` are the gate-weight tensor indices of
    // the host layers in layer order, `expert_bytes` what one expert occupies in each, `grant_bytes` the device bytes
    // the plan gives the resident experts (spares included, transient slots not).
    void configure_expert_residency(const std::vector<size_t>& keys, const std::vector<uint64_t>& expert_bytes,
                                    unsigned experts, uint64_t grant_bytes, unsigned max_slots, unsigned transient,
                                    int lag, int64_t hysteresis, uint64_t budget_bytes, unsigned heat_keep,
                                    unsigned seed_tokens, bool exchange) {
        {
        const std::lock_guard lock(device_.execution);
        if (!expert_slot_caches_.empty() || keys.empty() || keys.size() != expert_bytes.size() || transient < 8 || max_slots + transient + 1 > std::max(256u, experts))
            throw std::invalid_argument("expert residency must be configured once, before allocating slots");
        std::vector<shifter_native::residency::Driver::Layer> layers;
        for (size_t i = 0; i < keys.size(); ++i) layers.push_back({keys[i], expert_bytes[i]});
        shifter_native::residency::Parameters p;
        p.lag = lag; p.hysteresis = hysteresis; p.budget_bytes = budget_bytes; p.rule.keep = heat_keep;
        p.seed_tokens = int(seed_tokens);
        p.ram_victims = limited();
        p.exchange = p.ram_victims && exchange;
        residency_.configure(std::move(layers), int(experts), grant_bytes, int(max_slots), p);
        expert_cache_quota_ = experts;
        transient_slots_ = transient;
        gpu_expert_misses_ = true;
        }
        // A RAM-limited store has no host slab for the GPU to gather from: misses go to the CPU worker.
        enable_expert_offloading(seed_tokens);
    }

    // Before the first prefill: the expert banks of the host layers have no slab, so the store must exist already.
    void configure_expert_store(const std::vector<size_t>& keys, const std::vector<std::vector<size_t>>& planes, unsigned experts,
                                uint64_t ram_bytes, unsigned read_threads) {
        const std::lock_guard lock(device_.execution);
        if (!store_.chunks.empty() || keys.empty() || keys.size() != planes.size()) throw std::invalid_argument("invalid expert store plan");
        store_.bind(&device_, &host_weight_bytes_);
        // One pool chunk is one storage-buffer binding of the gather kernel: at most the range limit.
        store_.configure(path_, keys, planes, experts, ram_bytes, read_threads,
                         std::min<uint64_t>(max_operand, 4ull << 30),
                         [&](size_t tensor) { return shifter_native::host::ExpertTier::PlaneInfo{binding_.at(tensor)[2], extents_.at(tensor)[0]}; });
        store_.remember_plane_order(planes);
    }

    // The one dispatch mode of the shared offloading plan: shared expert recorded early, fused slot decode, the
    // seed prompt tail, asynchronous routes.
    void enable_expert_offloading(unsigned seed_tokens) {
        const std::lock_guard lock(device_.execution);
        if (!seed_tokens || seed_tokens > 2048) throw std::invalid_argument("invalid expert seed length");
        prompt_tail_ = seed_tokens;
        mailbox_enabled_ = device_.card().device_id == 0xe223;
    }

    using HostBytes = shifter_native::HostBytes;
    using DownloadPart = shifter_native::DownloadPart;
    static constexpr std::size_t kDownloadChunk = shifter_native::kDownloadChunk;
    // State of one slot that a native prefill hands over through the host. All sizes come from the receiving device.
    struct Piece { std::byte* base; uint64_t offset, bytes; };
    static uint64_t bytes_of(const std::vector<Piece>& pieces) {
        uint64_t total = 0;
        for (const auto& piece : pieces) total += piece.bytes;
        return total;
    }
    // Between begin_export and finish_export the exported parts only name their bytes, and all of them come in one stream through a ring of pinned chunks
    // (staged_download); outside, each comes at once.
    std::shared_ptr<HostBytes> download(const std::vector<Piece>& pieces) {
        auto held = std::make_shared<HostBytes>(bytes_of(pieces));
        auto* to = held->data();
        for (const auto& piece : pieces) {
            exports_.push_back({piece.base + piece.offset, to, piece.bytes});
            to += piece.bytes;
        }
        exported_.push_back(held);
        if (!exporting_) fetch_exports();
        return held;
    }
    void begin_export() {
        const std::lock_guard lock(device_.execution);
        if (exporting_) throw std::logic_error("an export is under way already");
        exports_.clear(); exported_.clear();
        exporting_ = true;
    }
    void finish_export() {
        const std::lock_guard lock(device_.execution);
        exporting_ = false;
        fetch_exports();
    }
    // The parts named so far will not be read: nothing was submitted for them, and later parts come at once again. After a failed finish_export
    // nothing is left to forget: its copies ran in the staging ring, which stays.
    void abort_export() {
        const std::lock_guard lock(device_.execution);
        exporting_ = false;
        exports_.clear(); exported_.clear();
    }
    void fetch_exports() {
        constexpr std::size_t ring = 8;
        static_assert(ring < Device::command_ring);         // a chunk's submission is waited for before its place comes round again
        const auto parts = std::move(exports_);
        const auto held = std::move(exported_);             // the bytes outlive the copies
        exports_.clear(); exported_.clear();
        if (!export_staging_) export_staging_ = std::make_unique<Buffer>(device_, ring * kDownloadChunk, Place::host);
        struct Link {
            Device& device;
            std::array<uint32_t, ring> submitted{};
            bool open = false;
            void enter() {}
            void start(std::byte* to, const std::byte* from, std::size_t bytes) {
                if (!open) { device.begin(); device.order(); open = true; }
                device.commands->copy(to, from, bytes);
            }
            void mark(std::size_t chunk) { submitted[chunk] = device.slot; device.kick(); open = false; }
            void wait(std::size_t chunk) { device.done[submitted[chunk]].wait(); }
        } link{device_};
        try { shifter_native::staged_download<Link>(parts, {static_cast<std::byte*>(export_staging_->mapped), ring * kDownloadChunk}, link); }
        catch (...) { device_.submit(); throw; }
        device_.submit();                                   // nothing is left under way
    }
    void upload(const std::vector<Piece>& pieces, const py::buffer& data) {
        const auto view = data.request();
        const auto total = bytes_of(pieces);
        if (std::size_t(view.size * view.itemsize) != total) throw std::invalid_argument("wrong SYCL state length");
        const auto placed = [](uint64_t bytes) { return (bytes + shifter_native::kDownloadAligned - 1) / shifter_native::kDownloadAligned * shifter_native::kDownloadAligned; };
        uint64_t room = 0;
        for (const auto& piece : pieces) room += placed(piece.bytes);
        const auto staging = scratch_buffer(device_, room, true);
        const auto* from = static_cast<const std::byte*>(view.ptr);
        uint64_t at = 0;
        for (const auto& piece : pieces) {
            std::memcpy(static_cast<std::byte*>(staging->mapped) + at, from, piece.bytes);
            device_.copy(staging->handle, piece.base, at, piece.offset, piece.bytes);
            from += piece.bytes;
            at += placed(piece.bytes);
        }
    }
    std::vector<DownloadPart> exports_;
    std::vector<std::shared_ptr<HostBytes>> exported_;
    std::unique_ptr<Buffer> export_staging_;
    bool exporting_ = false;
    static std::vector<Piece> index_pieces(const QsaIndexState& state, uint32_t last) {
        const uint64_t blocks = last / state.ratio_;
        std::vector<Piece> pieces;
        if (blocks) {
            pieces.push_back({state.keys_.view.base, state.keys_.view.offset, blocks * 128});
            pieces.push_back({state.scales_.view.base, state.scales_.view.offset, (blocks + 1) / 2 * 4});
        }
        for (uint32_t row = static_cast<uint32_t>(blocks) * state.ratio_; row < last; ++row)
            pieces.push_back({state.ring_.view.base, state.ring_.view.offset + uint64_t(row % state.ring_rows_) * 256, 256});
        return pieces;
    }

    void import_prefill(GdnState* gdn, PleState* ple, ProtectedAttentionState* attn,
                        const PackedOperand* bank, uint32_t n, py::buffer data, py::buffer second, uint32_t slot) {
        const std::lock_guard lock(device_.execution);
        if (!n || int(!!gdn)+int(!!ple)+int(!!attn)+int(!!bank)!=1)
            throw std::invalid_argument("invalid SYCL destination");
        auto upload = [&](std::byte* dst, uint64_t bytes, const py::buffer& blob, uint64_t at = 0) {
            const auto view = blob.request();
            if (std::size_t(view.size*view.itemsize)!=bytes) throw std::invalid_argument("wrong SYCL plane length");
            auto staging = scratch_buffer(device_, bytes, true);
            std::memcpy(staging->mapped, view.ptr, bytes);
            device_.copy(staging->handle,dst,0,at,bytes);
        };
        if (gdn && &gdn->device_==&device_ && slot<gdn->slots_) {
            upload(gdn->state_->handle,gdn->state_bytes(),data,slot*gdn->state_bytes());
            upload(gdn->history_->handle,gdn->history_bytes(),second,slot*gdn->history_bytes());
            gdn->positions_[slot]=n;
            gdn->projected_[slot]=true;
            gdn->lazy_[slot]={};
        } else if (ple && &ple->device_==&device_ && slot<ple->slots_) {
            upload(ple->history_->handle,ple->history_bytes_,data,slot*ple->history_bytes_);
            ple->positions_[slot]=n;
            ple->tail_[slot]=0;
        } else if (attn && &attn->device_==&device_ && n<=attn->capacity_) {
            upload(attn->cache_view().base,uint64_t(n)*attn->shape_.kv_heads*516,data,attn->cache_view().offset);
            attn->shape_.frontier=n;
        } else if (bank) {
            const auto view = data.request();
            const std::size_t routed = view.size*view.itemsize;
            if (!routed || routed%32 || routed>512*32)
                throw std::invalid_argument("invalid SYCL prompt routes");
            unsigned bytes=std::min<unsigned>(routed,prompt_tail_*32);
            auto sample=operand_buffer(bytes,true);
            std::memcpy(sample->mapped,static_cast<const char*>(view.ptr)+routed-bytes,bytes);
            prompt_routes_.insert_or_assign(bank->weights,PromptRoutes{std::move(sample),bytes/4});
        } else throw std::invalid_argument("foreign SYCL destination");
    }

    // The state of one sequence as bytes in host memory, for a prefix cache, and back (import_prefill takes the recurrent states). No batch may be open.
    // Behind a verified window the committed state may still lie beside its place: it is put there first.
    std::shared_ptr<HostBytes> export_gdn(GdnState& state, uint32_t slot) {
        const std::lock_guard lock(device_.execution);
        if (&state.device_ != &device_ || slot >= state.slots_ || state.failed_) throw std::invalid_argument("foreign SYCL state");
        state.flush_lazy(slot);
        return download({{state.state_->handle, slot * state.state_bytes(), state.state_bytes()},
                         {state.history_->handle, slot * state.history_bytes(), state.history_bytes()}});
    }
    std::shared_ptr<HostBytes> export_ple(PleState& state, uint32_t slot) {
        const std::lock_guard lock(device_.execution);
        if (&state.device_ != &device_ || slot >= state.slots_ || state.failed_) throw std::invalid_argument("foreign SYCL state");
        if (state.tail_[slot]) {                // the other sequences' windows may still be taken back
            device_.begin();
            state.record_settle(slot);
            device_.submit();
        }
        return download({{state.history_->handle, slot * state.history_bytes_, state.history_bytes_}});
    }
    // Keys and values of positions [first, last): what a checkpoint holds beyond an earlier one of the same text.
    std::shared_ptr<HostBytes> export_attention(const ProtectedAttentionState& state, uint32_t first, uint32_t last) {
        const std::lock_guard lock(device_.execution);
        if (&state.device_ != &device_ || first >= last || last > state.shape_.frontier || state.failed_) throw std::invalid_argument("foreign SYCL state");
        const auto cache = state.cache_view();
        const uint64_t row = uint64_t(state.shape_.kv_heads) * 516;
        return download({{cache.base, cache.offset + first * row, (last - first) * row}});
    }
    void import_attention(ProtectedAttentionState& state, uint32_t first, py::buffer data) {
        const std::lock_guard lock(device_.execution);
        const uint64_t row = uint64_t(state.shape_.kv_heads) * 516, bytes = [&] { const auto view = data.request(); return uint64_t(view.size * view.itemsize); }();
        if (&state.device_ != &device_ || first != state.shape_.frontier || !bytes || bytes % row || bytes / row > state.capacity_ - first)
            throw std::invalid_argument("invalid SYCL attention rows");
        const auto cache = state.cache_view();
        upload({{cache.base, cache.offset + first * row, bytes}}, data);
        state.shape_.frontier = first + static_cast<uint32_t>(bytes / row);
    }
    // The keys of the whole blocks below `last`, and the raw keys of the block that is open there.
    std::shared_ptr<HostBytes> export_index(const QsaIndexState& state, uint32_t last) {
        const std::lock_guard lock(device_.execution);
        if (&state.device_ != &device_ || !last || last > state.frontier_ || state.failed_) throw std::invalid_argument("foreign SYCL state");
        return download(index_pieces(state, last));
    }
    void import_index(QsaIndexState& state, uint32_t last, py::buffer data) {
        const std::lock_guard lock(device_.execution);
        if (&state.device_ != &device_ || !last || last > state.capacity_ || state.frontier_) throw std::invalid_argument("invalid SYCL index");
        upload(index_pieces(state, last), data);
        state.selection_frontier_ = state.frontier_ = last;
    }

    // The in-process SYCL prefill takes over the prefill workspace (D50/D51): give back the device scratch the general prefill's chunks cached,
    // which nothing needs until the next general prefill (it allocates again). Returns the bytes freed.
    uint64_t trim_scratch() {
        const std::lock_guard lock(device_.execution);
        if (!device_.scratch) return 0;
        device_.gpu->wait_idle();
        device_.scratch->release_held();
        const auto before = device_.scratch->statistics()[0];
        device_.scratch->drop_device_cache();
        return before - device_.scratch->statistics()[0];
    }

    // Raise the byte limits by a loan the caches will hold, or (negative) lower them once they returned it.
    void extend_device_budget(int64_t bytes) {
        const std::lock_guard lock(device_.execution);
        const auto change = static_cast<uint64_t>(bytes);
        if (const auto& budget = device_.buffer_budget; budget && budget->limit) {
            if (bytes < 0 && budget->live > budget->limit + change)
                throw std::logic_error("borrowed memory is still in use");
            budget->limit += change;
        }
        if (device_.device_ledger) device_.device_ledger->extend(bytes);
    }
    uint64_t resize_expert_cache(uint64_t bytes) {
        const std::lock_guard lock(device_.execution);
        return resize_expert_cache_locked(bytes);
    }

    std::array<uint64_t, 8> partial_layer_statistics() const {
        const std::lock_guard lock(device_.execution);
        return partial_layer_statistics_unlocked();
    }

    // Read every expert into the RAM store now. Without this the first prompt reads them from the file.
    void preload_expert_store() {
        const std::lock_guard lock(device_.execution);
        if (!limited()) throw std::invalid_argument("no expert RAM block store is configured");
        store_.preload_all();
    }

    // `routed` as for moe_decode, one entry per layer of the expert store.
    void prepare_partial_layer(const std::vector<std::array<PackedOperand, 3>>& routed) {
        const std::lock_guard lock(device_.execution);
        packed_kernels();
        prepare_partial(routed.size(), [&](size_t i, int experts) -> ExpertSlotCache& {
            if (routed[i][0].weights != store_.keys[i]) throw std::invalid_argument("partial placement needs the layers in store order");
            return expert_slot_cache(routed[i], uint32_t(experts));
        });
    }

    void reset_expert_cache(bool keep_prefill_slots = false) {
        const std::lock_guard lock(device_.execution);
        wait_for_residency_copies();
        prompt_routes_.clear();
        residency_.discard();
        leaving_experts_.clear();
        residency_fill_.clear();
        step_routes_.clear();
        for (auto& [_, cache] : expert_slot_caches_) {
            if (!keep_prefill_slots || !limited() || !residency_.configured()) {
                std::fill(cache.forward.begin(), cache.forward.end(), -1);
                std::fill(cache.directory.owners.begin(), cache.directory.owners.end(), -1);
                std::fill(cache.directory.last_used.begin(), cache.directory.last_used.end(), 0);
                cache.reset_staging();
            }
            cache.epoch = 0;
            cache.admission = {};
        }
    }

    // Queue the regions of one decode step in a shared recording. Returns false
    // when regions keep submitting
    // one by one.
    bool begin_batch() {
        const std::lock_guard lock(device_.execution);
        cache_resize_.check();
        publish_residency();
        return device_.begin_batch();
    }

    void kick() {
        const std::lock_guard lock(device_.execution);
        device_.kick();
    }

    // Submits what is recorded and leaves the batch without waiting. Only for work that holds no scratch of the pool (a replayed graph);
    // the next end_batch() waits for it too. False: nothing was submitted, the batch is as it was and must be waited for (diagnostics).
    bool leave_batch() {
        const std::lock_guard lock(device_.execution);
        device_.kick();
        device_.batching = false;
        if (device_.scratch) device_.scratch->hold = false;
        return true;
    }

    void end_batch(bool abort) {
        const std::lock_guard lock(device_.execution);
        device_.end_batch(abort);
        release_pass_bank();   // D60: after the waits, so no copy or read of the ring is pending
        residency_copy_pending_ = false;
        drain_routes();
        auto completed = std::exchange(slot_reports_, {});
        if (abort) forget_step();
        else finish_slot_reports(completed);     // also without reports: a drafted window hands over its routes in step_routes_
    }

    void qsa_advance_resident(QsaIndexState& state, const DeviceRows& rows, uint32_t tokens, uint32_t first_row = 0) {
        const std::lock_guard lock(device_.execution);
        const uint64_t bytes = uint64_t(tokens) * 640 * sizeof(float);
        const uint64_t offset = uint64_t(first_row) * 640 * sizeof(float);
        if (&state.device_ != &device_ || rows.owner != &device_ || rows.buffer->capacity < offset + bytes)
            throw std::invalid_argument("invalid resident QSA index rows");
        state.advance_resident({rows.buffer->handle, offset, bytes}, tokens);
    }

    // `window` rows per state (rows [i * window, (i + 1) * window) of `rows` belong to states[i]); with one row each the
    // shortlists of the sparse states go to one arena.
    void qsa_advance_resident_slots(const std::vector<QsaIndexState*>& states, const DeviceRows& rows, uint32_t window = 1) {
        const std::lock_guard lock(device_.execution);
        const auto count = static_cast<uint32_t>(states.size());
        if (!count || !window || window > 8 || rows.owner != &device_ ||
            rows.buffer->capacity < uint64_t(count) * window * 640 * sizeof(float))
            throw std::invalid_argument("invalid resident QSA index rows");
        if (window > 1) {
            if (device_.capturing()) throw std::logic_error("unexpected QSA windows during graph capture");
            const uint64_t bytes = uint64_t(window) * 640 * sizeof(float);
            for (auto* state : states)
                if (!state || &state->device_ != &device_) throw std::invalid_argument("invalid resident QSA index rows");
            if (count > 1 && QsaIndexState::advance_dense(states, {rows.buffer->handle, 0, count * bytes}, window)) return;
            std::shared_ptr<QsaIndexState::SelectionArena> lists;             // the shortlists of all windows, so that one launch attends for all
            if (count > 1 && std::any_of(states.begin(), states.end(), [&](const auto* s) { return s->needs_selection(window); })) {
                lists = std::make_shared<QsaIndexState::SelectionArena>();
                lists->scratch = scratch_view(device_, uint64_t(count) * window * states[0]->selection_stride() * sizeof(uint32_t));
            }
            for (uint32_t i = 0; i < count; ++i)
                states[i]->advance_resident_shared({rows.buffer->handle, i * bytes, bytes}, states[i]->needs_selection(window) ? lists : nullptr, i * window, window, device_.group_tree(i));
            return;
        }
        if (device_.capturing()) {
            auto& state = *states.at(0);
            if (count != 1 || !state.slot_commit_ || state.next_is_sparse())
                throw std::logic_error("unexpected QSA selection during dense graph capture");
            auto& kernel = *state.slot_commit_;
            const View position{graph_table_->handle, 0, 16};
            const View input{rows.buffer->handle, 0, 640 * sizeof(float)};
            kernel.bind({state.ring_.view, state.k_gain_.view, state.keys_.view, state.scales_.view,
                         input, position, input, input, input});
            compute_barrier();
            kernel.record(device_.commands, 0, kernel.project,
                          QsaIndexState::Commit{0, 1, state.ring_rows_, state.ratio_, state.rotary_, state.theta_, state.epsilon_}, 1, 1);
            compute_barrier();
            state.selection_frontier_ = state.frontier_++;
            return;
        }
        std::shared_ptr<QsaIndexState::SelectionArena> arena;
        for (const auto* state : states)
            if (!state || &state->device_ != &device_) throw std::invalid_argument("invalid resident QSA index rows");
        if (count > 1 && QsaIndexState::advance_dense(states, {rows.buffer->handle, 0, uint64_t(count) * 640 * sizeof(float)}, 1)) return;
        for (const auto* state : states) {
            if (state->next_is_sparse() && !arena) {
                arena = std::make_shared<QsaIndexState::SelectionArena>();
                arena->scratch = scratch_view(device_, uint64_t(count) * states[0]->selection_stride() * sizeof(uint32_t));
            }
        }
        for (uint32_t i = 0; i < count; ++i)
            states[i]->advance_resident_shared({rows.buffer->handle, uint64_t(i) * 640 * sizeof(float), 640 * sizeof(float)},
                                               states[i]->next_is_sparse() ? arena : nullptr, i);
    }

    auto create_ple(uint32_t width, uint32_t streams, uint32_t taps, uint32_t dilation,
                    float epsilon, std::span<const float> filter, const std::array<std::vector<float>, 3>& gains,
                    uint32_t slots) {
        return std::make_unique<PleState>(device_.uuid, width, streams, taps, dilation,
                                          epsilon, filter, gains, &device_, slots);
    }

    auto create_attention(uint32_t heads, uint32_t kv_heads, uint32_t capacity) {
        return std::make_unique<ProtectedAttentionState>(device_.uuid, heads, kv_heads, capacity, &device_);
    }

    // The attention states of all slots of one layer, sharing one cache arena.
    auto create_attention_slots(uint32_t heads, uint32_t kv_heads, uint32_t capacity,
                                uint32_t slots, bool host_cache) {
        return ProtectedAttentionState::create_slots(device_, heads, kv_heads, capacity, slots, host_cache);
    }

    auto create_qsa_index(uint32_t capacity, uint32_t ratio, uint32_t budget,
                          uint32_t rotary, float theta, float epsilon,
                          std::span<const float> query_gain, std::span<const float> key_gain) {
        const std::lock_guard lock(device_.execution);
        return std::make_unique<QsaIndexState>(device_, capacity, ratio, budget, rotary, theta,
                                               epsilon, query_gain, key_gain);
    }

    auto create_gdn(uint32_t qk_heads, uint32_t value_heads, uint32_t width,
                    float query_scale, float epsilon, uint32_t slots = 1) {
        return std::make_unique<GdnState>(device_.uuid, qk_heads, value_heads, width,
                                          query_scale, epsilon, &device_, slots);
    }

    View view(size_t tensor, uint64_t required) const {
        auto [slab, offset, bytes] = binding_.at(tensor);
        if (required > bytes || aligned(required, 4) > max_operand)
            throw std::invalid_argument("projection range exceeds a tensor or the device storage-buffer limit");
        if (const auto uploaded = staged_views_.find(tensor); uploaded != staged_views_.end())
            return {uploaded->second.base, uploaded->second.offset, std::min(aligned(required, 4), uploaded->second.range)};
        if (staged_weights_) {
            const auto staged = staged_weights_->find(tensor);
            if (staged != staged_weights_->end())
                return {staged->second->handle, 0, aligned(required, 4)};
        }
        if (slab == kUnplaced) throw std::logic_error("an expert bank of the RAM-limited store has no device view");
        return {buffers_[slab]->handle, offset, aligned(required, 4)};
    }

    // `route_rows`: `tokens` counts routed rows (tokens x 8 paths) that the grouped kernels index through a job list, not a
    // grid dimension, so the 65,535 workgroup limit of the y dimension does not apply.
    Projection parameters(const PackedOperand& operand, uint32_t tokens, bool route_rows = false) const {
        const auto [weights, scales, signs, columns, row_offset, rows, bits, book, second_book] = operand;
        const bool siq = bits == 12 || bits == 14 || bits == 17;
        if (!columns || columns > 32768 || !rows || !tokens ||
            (!route_rows && tokens > max_groups) ||
            row_offset > 524288 || rows > 524288 - row_offset ||
            (!siq && bits != 4 && bits != 5 && bits != 6 && bits != 8 && bits != 9 && bits != 16) ||
            (bits != 8 && bits != 16 && columns % 32) || (signs >= 0 && columns % 512) ||
            (siq && book < 0) || (bits == 17 && second_book < 0))
            throw std::invalid_argument("unsupported packed projection shape: columns " + std::to_string(columns) +
                                        ", rows " + std::to_string(rows) + ", row offset " + std::to_string(row_offset) +
                                        ", tokens " + std::to_string(tokens) + ", bits " + std::to_string(bits));
        const uint32_t block_stride = bits == 8 ? 1 : bits == 9 ? 36 : 4 * bits + 2;      // SQ9 has no state bytes
        const uint32_t row_stride = siq ? columns / 32 * bits
                                  : bits == 8 ? columns
                                  : bits == 16 ? 2 * columns
                                  : columns / 32 * block_stride;
        if (uint64_t(row_offset + rows) * row_stride > (uint64_t(1) << 29))
            throw std::invalid_argument("packed projection exceeds its 32-bit bit-address range");
        return {columns, rows, row_offset, bits, row_stride, block_stride, 2, uint32_t(signs >= 0), tokens, 0};
    }

    // Dense projections of many tokens run on coop-matrix GEMMs. SQ8 weights take INT8 activations (A8, per token and
    // 512-column group) after the Hadamard rotation, where the quantisation noise is small and uniform. Unrotated
    // activations (outlier-rich) and BF16 weights take the FP16 GEMM, which keeps the activations unquantised.
    bool dense_gemm_shape(const Projection& params) const {
        return !device_.wide_decode && params.tokens >= kDenseGemmTokens &&
               params.columns % 64 == 0 && params.rows % 8 == 0 && params.mapped_rows <= 1 &&
               params.output_stride % 4 == 0 && params.output_offset % 4 == 0;
    }

    // Projections whose packed SQ4, SQ5 or SQ6 rows are expanded to SQ8's signed bytes for the INT8 GEMMs, in scratch of one projection of
    // at most 32 MiB (an output head is larger and scores few rows). The packed rows stay the only resident copy.
    static bool expands_rows([[maybe_unused]] const Projection& params) {
        return params.bits >= 4 && params.bits <= 6 && params.row_stride % 4 == 0 && !params.mapped_rows &&
               uint64_t(params.row_offset + params.rows) * params.columns <= (32u << 20);
    }
    // The up projection of a mixer in packed rows, expanded for the matrix kernel that also mixes.
    bool expands_hc_up(KernelSet& packed, const Projection& up) const {
        return up.tokens >= 128 && up.bits != 8 && expands_rows(up) && packed.find("hc_up_mix_m8");
    }
    static Projection expanded(Projection params) {
        if (params.bits != 8 && expands_rows(params)) { params.bits = 8; params.row_stride = params.columns; params.block_stride = 1; }
        return params;
    }

    bool stages_int8_codes(const Projection& params) const {
        return dense_gemm_shape(params) && (params.bits == 8 || expands_rows(params)) && params.uses_signs && params.columns % 128 == 0 &&
               params.rows >= 64;
    }

    bool use_int8_gemm(const Projection& params) const { return stages_int8_codes(params); }

    bool use_f16_gemm(const Projection& params) const {
        if (params.bits == 9) {      // every window beyond the decode kernels, of any row count: the general kernels do not read SQ9
            auto whole = params;
            whole.rows = (params.rows + 7) / 8 * 8;
            whole.tokens = std::max(params.tokens, kDenseGemmTokens);
            return params.tokens > 8 && dense_gemm_shape(whole) && f16_gemm_ready(params);
        }
        return dense_gemm_shape(params) &&
               (params.bits == 8 || params.bits == 16) && !use_int8_gemm(params);
    }

    // The 16-lane fp16 GEMM (dense_f16_gemm16) runs the f16 / bf16 projections of dense_gemm_shape.
    bool f16_gemm_ready(const Projection& params) const {
        const uint32_t row_bytes = params.bits == 9 ? params.columns / 32 * 36 : params.bits == 16 ? params.columns * 2 : params.columns;
        return f16_gemm_ && (params.bits != 9 || f16_gemm_->find("pack_f16_b9")) && params.columns % 64 == 0 && (params.rows % 8 == 0 || params.bits == 9) && params.mapped_rows <= 1 &&
               params.row_stride >= row_bytes && params.row_stride % 4 == 0 &&
               params.output_stride % 4 == 0 && params.output_offset % 4 == 0;
    }

    bool protected_dense(const Projection& params) const {
        return params.columns <= 8192;
    }

    KernelRef protected_prepare(const KernelSet& dispatch, uint32_t columns) const {
        if (columns > 4096) {
            if (const auto wide = dispatch.find("prepare_dense_a8_wide")) return wide;
        }
        return dispatch.find(columns <= 2048 ? "prepare_dense_a8_rotated" :
                             columns <= 4096 ? "prepare_dense_a8_rotated_r2" : "prepare_dense_a8_rotated_r4");
    }

    std::array<View, 9> projection_views(
        const PackedOperand& operand, const Projection& params, View source,
        View rotation, View result,
        const std::array<View, 2>* shared_codes = nullptr) {
        const auto limit = max_operand;
        if (std::max({source.range, rotation.range, result.range}) > limit)
            throw std::invalid_argument("projection input or output exceeds the storage-buffer limit");
        const uint64_t physical_rows = params.row_offset + uint64_t(params.rows);
        const auto bits = operand.bits;
        const uint64_t book_bytes = bits == 12 ? 1024 : bits == 14 ? 4096 : bits == 17 ? 512 : 0;
        std::array<View, 9> views{view(operand.weights, physical_rows * params.row_stride),
                bits == 16 ? source : view(operand.scales, physical_rows * 2),
                operand.signs >= 0 ? view(static_cast<size_t>(operand.signs), params.columns) : source,
                source, rotation, result,
                book_bytes ? view(static_cast<size_t>(operand.book), book_bytes) : source,
                bits == 17 ? view(static_cast<size_t>(operand.second_book), 1024) : source, source};
        if (stages_int8_codes(params) && shared_codes) {
            views[6] = (*shared_codes)[0];
            views[7] = (*shared_codes)[1];
        } else if (stages_int8_codes(params)) {
            // Activation codes and per-(token, 512-column group) scales, alive until the region ends.
            // a multiple of eight tokens: the 16-lane dense GEMM reads whole fragments of eight tokens
            const uint64_t code_bytes = uint64_t((params.tokens + 7) / 8 * 8) * params.columns;
            const uint32_t scale_words = protected_dense(params) ? 66 : (params.columns + 511) / 512;
            const uint64_t scale_bytes = uint64_t(params.tokens) * scale_words * sizeof(float);
            auto codes = std::make_shared<ScratchPool::Lease>(scratch_buffer(device_, code_bytes));
            auto scales = std::make_shared<ScratchPool::Lease>(scratch_buffer(device_, scale_bytes));
            views[6] = {(*codes)->handle, 0, code_bytes};
            views[7] = {(*scales)->handle, 0, scale_bytes};
            device_.region_scratch.push_back(std::move(codes));
            device_.region_scratch.push_back(std::move(scales));
        }
        return views;
    }

    FloatOutput project(size_t weights, size_t scales, int64_t signs,
                               std::span<const float> input, uint32_t columns, uint32_t row_offset,
                               uint32_t rows, uint32_t bits, int64_t book, int64_t second_book,
                               const std::vector<uint32_t>& row_map, const DeviceRows* resident_input = nullptr,
                               DeviceRows* resident_output = nullptr, uint32_t output_stride = 0,
                               uint32_t output_offset = 0, const DeviceRows* resident_row_map = nullptr,
                               uint32_t row_map_extent = 0, uint64_t row_map_offset = 0,
                               uint32_t region = 0) {
        const std::lock_guard lock(device_.execution);
        constexpr std::array regions{"other", "attention", "recurrent", "output head", "Engram"};
        const shifter_native::KernelRegion scope(region_, regions.at(region));
        const PackedOperand operand{weights, scales, signs, columns, row_offset, rows, bits, book, second_book};
        const auto tokens = input_tokens(input, resident_input, columns);
        auto params = parameters(operand, tokens);
        if (output_stride && output_stride < output_offset + rows)
            throw std::invalid_argument("projection output stride is too small");
        params.output_stride = output_stride;
        params.output_offset = output_offset;
        if (native_list_) native_note_projection(operand, region, row_map.empty() && !resident_row_map, resident_input, resident_output, output_stride, output_offset);
        auto storage_extent = params;
        if (!row_map.empty()) {
            const auto highest = *std::max_element(row_map.begin(), row_map.end());
            if (row_map.size() != rows || highest >= 524288 ||
                uint64_t(highest + 1) * params.row_stride > (uint64_t(1) << 29))
                throw std::invalid_argument("invalid packed projection row map");
            params.mapped_rows = 1;
            storage_extent.row_offset = 0;
            storage_extent.rows = highest + 1;
        } else if (resident_row_map) {
            // a persistent row map (device rows of uint32): physical row = map[output row]; `row_map_extent` is one past
            // the largest physical row it names
            if (!row_map_extent || row_map_extent > 524288 ||
                uint64_t(row_map_extent) * params.row_stride > (uint64_t(1) << 29) ||
                !resident_row_map->buffer || resident_row_map->buffer->capacity < row_map_offset + uint64_t(rows) * sizeof(uint32_t) || row_map_offset % 256)
                throw std::invalid_argument("invalid packed projection row map");
            params.mapped_rows = 1;
            storage_extent.row_offset = 0;
            storage_extent.rows = row_map_extent;
        }
        const auto input_bytes = uint64_t(tokens) * columns * sizeof(float);
        const auto output_bytes = static_cast<uint64_t>(tokens) * (output_stride ? output_stride : rows) * sizeof(float);
        if (std::max(input_bytes, output_bytes) > max_operand)
            throw std::invalid_argument("projection input or output exceeds the storage-buffer limit");
        const auto source = activation_input(input, resident_input, input_bytes);
        const auto rotated = signs >= 0 ? scratch_buffer(device_, input_bytes) : ScratchPool::Lease{};
        const auto output = activation_output(resident_output, output_bytes);
        ScratchPool::Lease mapping;
        const auto source_view = source.view;
        auto& dispatch = packed_kernels();
        auto views = projection_views(operand, storage_extent, source_view,
                                      {rotated ? rotated->handle : source_view.base, 0, input_bytes},
                                      output.view);
        if (!row_map.empty()) {
            auto bytes = row_map.size() * sizeof(uint32_t);
            mapping = scratch_buffer(device_, bytes, true);
            std::memcpy(mapping->mapped, row_map.data(), bytes);
            views[8] = {mapping->handle, 0, bytes};
        } else if (resident_row_map) {
            views[8] = {resident_row_map->buffer->handle, row_map_offset, uint64_t(rows) * sizeof(uint32_t)};
        }
        dispatch.bind(views);
        const bool fused = signs >= 0 && fuse_rotation(dispatch, params);
        device_.begin();
        if (resident_input) compute_barrier();
        if (signs >= 0) {
            record_rotation(dispatch, 0, params, fused, false);
            compute_barrier();
        }
        record_projection(dispatch, 0, params, fused);
        if (resident_output) {
            device_.end_region();
            return {};
        }
        return finish(*output.buffer, output_bytes);
    }

    // SHIFTER_NATIVE_VERIFY=1: beside one verification pass of the present path, the native launch list of the same pass
    // (native/pass/verify.h) is filled from the pointers that path uses and built. Nothing of it is submitted.
    std::string native_begin(uint32_t rows, uint32_t layers, int engram_layer, uint32_t sequences, bool repeatable,
                             uint32_t banks_off_card) {
        shifter::qwen4_moe::sycl_native::PassFacts facts;
        facts.rows = rows;
        facts.sequences = sequences;
        facts.repeatable = repeatable;
        facts.expert_banks_off_card = banks_off_card;
        if (const char* why = shifter::qwen4_moe::sycl_native::present_path_reason(facts)) return why;
        native_list_ = std::make_unique<NativeList>(int(rows), int(layers), engram_layer);
        return {};
    }
    void native_layer(int layer) {
        if (native_list_) native_list_->list.layer(layer);
    }
    std::string native_end() {
        const auto list = std::move(native_list_);
        return list ? list->list.report() : "no native list";
    }

    // One layer's weights for the native half layer, where the store has them. Null: another format, several input rotations, or operands that are staged or
    // have not been bound by the present path yet. Residency is the caller's to say (GdnWeights::resident, verify_gate.h).
    std::optional<shifter_sycl::native::pass::GdnWeights> native_gdn_weights(const GdnState& state, const std::array<PackedOperand, 5>& weights) const {
        using namespace shifter_sycl::native::pass;
        const std::lock_guard lock(device_.execution);
        if (&device_ != &state.device_ || staged_weights_ || !state.filter_) return std::nullopt;      // the first present call uploads the row maps
        const std::array<std::pair<uint32_t, uint32_t>, 5> shapes{{{kGdnChannels, kGdnWidth}, {kGdnHeads, kGdnWidth}, {kGdnHeads, kGdnWidth},
                                                                  {kGdnInner, kGdnWidth}, {kGdnWidth, kGdnInner}}};
        const auto at = [](const View& v) {
            return static_cast<const std::byte*>(v.base + v.offset);
        };
        GdnWeights w;
        GdnProjection* const to[5] = {&w.qkv, &w.a, &w.b, &w.z, &w.output};
        for (size_t i = 0; i < weights.size(); ++i) {
            const auto& p = weights[i];
            if (p.bits != 8 || p.signs < 0 || p.rows != shapes[i].first || p.columns != shapes[i].second || (i < 4 && p.signs != weights[0].signs) ||
                staged_views_.contains(p.weights) || staged_views_.contains(p.scales) || staged_views_.contains(size_t(p.signs))) return std::nullopt;
            const bool mapped = state.maps_[i] != nullptr;
            const uint32_t stored = mapped ? state.map_rows_[i] : p.first_row + p.rows;
            to[i]->codes = at(view(p.weights, uint64_t(stored) * p.columns));
            to[i]->scales = at(view(p.scales, uint64_t(stored) * 2));
            to[i]->map = mapped ? reinterpret_cast<const uint32_t*>(at({state.maps_[i]->handle, 0, state.map_bytes_[i]})) : nullptr;
            to[i]->first = mapped ? 0 : p.first_row;
            to[i]->stored = stored;
        }
        w.input_signs = at(view(size_t(weights[0].signs), kGdnWidth));
        w.output_signs = at(view(size_t(weights[4].signs), kGdnInner));
        return w;
    }

    FloatOutput gdn_layer(GdnState& state,
                          const std::array<PackedOperand, 5>& weights,
                          const std::array<std::vector<uint32_t>, 5>& row_maps,
                          std::span<const float> input, std::span<const float> taps,
                          std::span<const float> control_gain, std::span<const float> norm_gain,
                          bool sigmoid_gate, float epsilon, bool scan,
                          const std::vector<uint32_t>& slots = {}, uint32_t slot = 0,
                          const DeviceRows* resident_input = nullptr, DeviceRows* resident_output = nullptr) {
        if (native_list_ && slots.empty()) native_note_gdn(state, weights, slot, resident_input, resident_output, sigmoid_gate, epsilon);
        const std::lock_guard lock(device_.execution);
        const shifter_native::KernelRegion scope(region_, "recurrent");
        const auto& [qkv, a, b, z, out] = weights;
        const auto heads = state.geometry_.value_heads;
        const auto tokens = input_tokens(input, resident_input, qkv.columns);
        if (&device_ != &state.device_ || qkv.rows != state.channels_ || a.rows != heads || b.rows != heads ||
            z.rows != state.rows_ || out.columns != state.rows_ || out.rows != qkv.columns ||
            a.columns != qkv.columns || b.columns != qkv.columns || z.columns != qkv.columns ||
            taps.size() != size_t(state.channels_) * 4 || control_gain.size() != 2 * heads ||
            norm_gain.size() != state.geometry_.value_width || !(epsilon > 0) || !std::isfinite(epsilon))
            throw std::invalid_argument("invalid GDN packed layer binding");
        const auto x = activation_input(input, resident_input, uint64_t(tokens) * qkv.columns * sizeof(float));
        if (!state.filter_) {
            state.filter_ = persistent_upload(device_, taps.data(), taps.size_bytes());
            state.control_ = persistent_upload(device_, control_gain.data(), control_gain.size_bytes());
            state.gain_ = persistent_upload(device_, norm_gain.data(), norm_gain.size_bytes());
        }
        const View filter{state.filter_->handle, 0, taps.size_bytes()};
        const View control{state.control_->handle, 0, control_gain.size_bytes()};
        const View gain{state.gain_->handle, 0, norm_gain.size_bytes()};
        auto& packed = packed_kernels();
        // bf16 interfaces of the fused prefill chain: qkv and z are stored as bf16 by their INT8 GEMMs, the normalised GDN
        // output as bf16 for the out projection's rotation (bit-identical: every consumer rounds to bf16 first). Only for
        // large chunks (the ingress kernel with bf16 input wins from about 2,500 tokens on) and when all three projections
        // take the fused INT8 path.
        const auto projection_bytes = [&](const PackedOperand& bank, bool half = false) {
            return uint64_t(tokens) * bank.rows * (half ? sizeof(uint16_t) : sizeof(float));
        };
        const auto normalized = scratch_view(device_, projection_bytes(z, false));
        const std::array<ScratchView, 5> results{
            scratch_view(device_, projection_bytes(qkv, false)), scratch_view(device_, projection_bytes(a)),
            scratch_view(device_, projection_bytes(b)), scratch_view(device_, projection_bytes(z, false)),
            activation_output(resident_output, projection_bytes(out))};
        std::array<ScratchView, 5> rotations;
        std::array<Projection, 5> params;
        std::array<bool, 5> prepare{}, fused{}, keep_rotated{};
        std::array<size_t, 5> owners{0, 1, 2, 3, 4};
        std::array<std::array<View, 2>, 5> codes{};
        for (size_t i = 0; i < weights.size(); ++i) {
            const auto& weight = weights[i];
            const auto source = i == 4 ? normalized.view : x.view;
            auto rotated = source;
            params[i] = parameters(weight, tokens);
            auto storage = params[i];
            if (weight.signs >= 0) {
                size_t owner = i;
                if (i != 4) {
                    for (size_t earlier = 0; earlier < i; ++earlier) {
                        if (weights[earlier].signs == weight.signs) {
                            owner = earlier;
                            break;
                        }
                    }
                }
                if (owner == i) {
                    rotations[i] = scratch_view(device_, source.range);
                    prepare[i] = true;
                }
                owners[i] = owner;
                rotated = rotations[owner].view;
            }
            // Row maps are validated and uploaded on first use; later calls may pass
            // empty maps and reuse the device copy.
            const auto& map = row_maps[i];
            if (!map.empty() && !state.maps_[i]) {
                const auto max_row = *std::max_element(map.begin(), map.end());
                if (map.size() != weight.rows || max_row >= 524288 ||
                    uint64_t(max_row + 1) * storage.row_stride > (uint64_t(1) << 29))
                    throw std::invalid_argument("invalid GDN packed row map");
                state.maps_[i] = persistent_upload(device_, map.data(), map.size() * sizeof(uint32_t));
                state.map_rows_[i] = max_row + 1;
                state.map_bytes_[i] = map.size() * sizeof(uint32_t);
            }
            if (state.maps_[i]) {
                storage.row_offset = 0;
                storage.rows = state.map_rows_[i];
                params[i].mapped_rows = 1;
            }
            const bool eligible = weight.signs >= 0 && use_int8_gemm(params[i]);
            if (weight.signs >= 0) {
                if (owners[i] == i) fused[i] = eligible && fuse_rotation(packed, params[i]);
                else if (!(fused[owners[i]] && eligible)) keep_rotated[owners[i]] = true;
            }
            const bool share = weight.signs >= 0 && owners[i] != i && fused[owners[i]] && eligible;
            auto views = projection_views(weight, storage, source, rotated, results[i].view,
                                          share ? &codes[owners[i]] : nullptr);
            if (weight.signs >= 0 && owners[i] == i && fused[i]) codes[i] = {views[6], views[7]};
            if (state.maps_[i]) views[8] = {state.maps_[i]->handle, 0, state.map_bytes_[i]};
            packed.bind(views, i);
        }
        if (resident_output) resident_output->update_bf16 = false;
        {
            std::array<bool, 5> bf16_output{false, false, false, false, false};
            choose_code_layout(params, owners, fused, bf16_output);
            // the output projection's codes come from the fused output kernels, which write plain rows
        }
        device_.begin();
        if (resident_input || resident_output) compute_barrier();
        // The verifier can issue Z alongside the checkpointed recurrence.
        // Only the output gate reads Z, so both producers meet at one barrier.
        const bool overlap_verify_z = verify_capture_ && state.snapshot_armed_ && !use_int8_gemm(params[3]) && (device_.optimized_verification);
        bool defer_z = false;
        const auto record_inputs = [&] {
            for (size_t i = 0; i < 4; ++i)
                if (prepare[i]) record_rotation(packed, i, params[i], fused[i], keep_rotated[i]);
            compute_barrier();
            const bool paired = gdn_pair_ && tokens == 1 && !consistent_decode_ &&
                heads == 32 && qkv.rows == 8192 && z.rows == 4096 &&
                std::all_of(params.begin(), params.begin() + 4, [](const Projection& p) {
                    return p.columns == 2048 && p.bits == 8 && p.row_stride == 2048 && p.scale_stride == 2 &&
                           p.uses_signs && !p.output_offset && p.mapped_rows <= 1;
                });
            if (paired) {
                const auto pair = [&](size_t main, size_t control_index) {
                    const auto& x = packed.bound[main];
                    const auto& y = packed.bound[control_index];
                    gdn_pair_->bind12({x[0], x[1], x[4], x[5], x[8], y[0], y[1], y[4], y[5], y[8]}, 0);
                    const auto& u = params[main];
                    const auto& v = params[control_index];
                    struct PairArgs { uint32_t offset0, offset1, mapped0, mapped1; };
                    gdn_pair_->record(device_.commands, 0, gdn_pair_->find("gdn_pair"),
                                      PairArgs{u.row_offset, v.row_offset, u.mapped_rows, v.mapped_rows},
                                      (u.rows + 32) / 4, 1);
                };
                pair(0, 1);
                pair(3, 2);
            } else {
                // Ingress reads QKV and controls. Z is first consumed after recurrence.
                defer_z = device_.capturing() && device_.inventory.overlap && slots.size() == 1;
                for (size_t i = 0; i < ((defer_z || overlap_verify_z) ? 3u : 4u); ++i)
                    record_projection(packed, i, params[i], fused[owners[i]] && use_int8_gemm(params[i]),
                                      false);
            }
        };
        if (replay_decode(tokens)) {
            device_.replay_region(true, record_inputs, &packed, packed.bound[0], packed.bound[1],
                                  packed.bound[2], packed.bound[3], params, prepare, fused, keep_rotated,
                                  owners, false);
        } else {
            record_inputs();
        }
        compute_barrier();
        if (defer_z) {
            record_projection(packed, 3, params[3], fused[owners[3]] && use_int8_gemm(params[3]), false);
            ++device_.inventory.independent;
        }
        // The out projection alone reads the unrotated activation, so the norm can write the rotated block itself
        // (gdn_output_rotate, the same bits): one decode slot, or a short window of one sequence (up to 8 tokens).
        // SHIFTER_SYCL_NORM_ROTATE=0: only the single decode slot, as before.
        const bool rotate_output = (slots.empty() ? tokens <= 8 : tokens == 1) &&
            prepare[4] && !fused[4] && out.columns == 4096 && state.norm_->find("gdn_output_rotate");
        std::function<void()> before_output;
        if (overlap_verify_z) {
            before_output = [&] {
                record_projection(packed, 3, params[3], false, false);
                ++device_.inventory.independent;
            };
        }
        const auto core = state.record_projected(tokens, sigmoid_gate, epsilon, scan,
            {results[0].view, results[1].view, results[2].view, results[3].view,
             filter, control, gain, rotate_output ? rotations[4].view : normalized.view,
             rotate_output ? view(static_cast<size_t>(out.signs), out.columns) : View{}},
             slots.empty() ? nullptr : &slots, slot, false,
             nullptr, before_output);
        compute_barrier();
        if (prepare[4] && !rotate_output) {
            record_rotation(packed, 4, params[4], fused[4], false, false);
            compute_barrier();
        }
        record_projection(packed, 4, params[4], fused[4], false);
        state.finish(tokens, resident_output != nullptr, slots.empty() ? nullptr : &slots, slot);
        if (slots.empty()) state.projected_[slot] = true;
        if (resident_output) return {};
        const auto* result = static_cast<const float*>(results[4].buffer->mapped);
        return {result, result + size_t(tokens) * out.rows};
    }

    FloatOutput attention_layer(ProtectedAttentionState& state,
                                const std::array<PackedOperand, 4>& weights, std::span<const float> input,
                                std::span<const float> q_gain, std::span<const float> k_gain,
                                uint32_t rotary, float theta, float epsilon, const QsaIndexState* index,
                                const DeviceRows* resident_input = nullptr, DeviceRows* resident_output = nullptr) {
        ProtectedAttentionState* states[1] = {&state};
        const QsaIndexState* indexes[1] = {index};
        return attention_impl(states, weights, input, q_gain, k_gain, rotary, theta, epsilon, indexes,
                              resident_input, resident_output);
    }

    // One token per state: the projections run once for all tokens, every sequence then prepares,
    // appends to and attends over its own cache.
    FloatOutput attention_layer_slots(const std::vector<ProtectedAttentionState*>& states,
                                      const std::array<PackedOperand, 4>& weights,
                                      std::span<const float> q_gain, std::span<const float> k_gain,
                                      uint32_t rotary, float theta, float epsilon,
                                      const std::vector<const QsaIndexState*>& indexes,
                                      const DeviceRows* resident_input, DeviceRows* resident_output) {
        return attention_impl(states, weights, {}, q_gain, k_gain, rotary, theta, epsilon, indexes,
                              resident_input, resident_output);
    }

    // One decode token per state, all rows in three dispatches (prepare_qkv, cache append, attention) driven by a slot table
    // {position, cache base, page base, shortlist base} per row. The states must share one arena (or be a single state).
    // Where a window is a draft tree the table goes on with {place of its key and value, position of its window, path} per row (kInTable).
    // Returns false, having recorded nothing, when the rows cannot be batched.
    bool record_slot_attention(std::span<ProtectedAttentionState* const> states, std::span<const QsaIndexState* const> indexes,
                               uint32_t rotary, float theta, float epsilon, const View& qg,
                               const View& k, const View& v,
                               const View& q_norm, const View& k_norm,
                               const View& attended, std::vector<ScratchView>& keep,
                               uint32_t verify_rows = 0, uint32_t window = 1) {
        // `window` rows of each state; verify_rows: the one state's rows in a graph capture
        const auto rows = verify_rows ? verify_rows : static_cast<uint32_t>(states.size()) * window;
        auto& first = *states[0];
        if (window > 1 && device_.rope_axes.base) return false;
        if (rows == 0 || rows > (device_.wide_decode ? 32u : 16u) || !first.dispatch_ || !first.prepare_ ||
            !first.dispatch_->find("protected_append_slots") || !first.prepare_->find("prepare_qkv_slots"))
            return false;
        const auto* arena = first.arena_.get();
        for (const auto* each : states) {
            if (each->arena_.get() != arena || (!verify_rows && rows > 1 && !arena) ||
                each->shape_.frontier + window > each->capacity_ || each->failed_ ||
                each->shape_.heads != first.shape_.heads || each->shape_.kv_heads != first.shape_.kv_heads)
                return false;
        }
        // The shortlists: rows without one attend densely; the others must live in one arena (or be the only row).
        constexpr uint32_t dense_row = 0xffffffffu;
        namespace wt = shifter::window_tree;
        const bool trees = !verify_rows && std::any_of(device_.group_trees.begin(), device_.group_trees.end(), [](uint32_t tree) { return tree != 0; });
        if (trees && (window > wt::kRows || device_.capturing() || !first.prepare_->find("prepare_append_slots")))
            throw std::logic_error("draft trees of several sequences need the folded append and the split attention");
        std::vector<uint32_t> table(size_t(rows) * (trees ? 8 : 4));
        std::shared_ptr<QsaIndexState::SelectionArena> lists;
        View list_view = attended;
        uint32_t list_stride = 0, list_capacity = 0;
        for (uint32_t i = 0; i < rows; ++i) {
            const uint32_t slot_row = verify_rows ? 0 : i / window, in_window = verify_rows ? i : i % window;
            const auto* state = states[slot_row];
            const auto selection = indexes[slot_row] ? indexes[slot_row]->selection_view(device_, state->shape_.frontier, window)
                                                     : QsaIndexState::Selection{};
            uint32_t list_base = dense_row;
            if (selection.view.base) {
                if (selection.arena) {
                    if (lists && lists != selection.arena) return false;
                    lists = selection.arena;
                    list_view = lists->scratch.view;
                    list_base = (selection.row + in_window) * selection.stride;
                } else if (rows == 1) {
                    list_view = selection.view;
                    list_base = 0;
                } else {
                    return false;
                }
                list_stride = selection.stride;
                list_capacity = selection.capacity;
            }
            const uint32_t tree = trees ? device_.group_tree(slot_row) : 0u;
            if (trees) {
                table[size_t(rows + i) * 4 + 0] = state->shape_.frontier + in_window;
                table[size_t(rows + i) * 4 + 1] = state->shape_.frontier;
                table[size_t(rows + i) * 4 + 2] = wt::path(tree, in_window);
            }
            table[size_t(i) * 4 + 0] = state->shape_.frontier + wt::depth(tree, in_window);
            table[size_t(i) * 4 + 1] = arena ? uint32_t(uint64_t(state->slot_) * state->cache_bytes_ / sizeof(uint32_t)) : 0;
            table[size_t(i) * 4 + 2] = 0;
            table[size_t(i) * 4 + 3] = list_base;
        }
        const auto heads = first.shape_.heads, kv_heads = first.shape_.kv_heads;
        const uint64_t query_bytes = uint64_t(rows) * heads * 256 * sizeof(float);
        const uint64_t key_bytes = uint64_t(rows) * kv_heads * 256 * sizeof(float);
        keep.push_back(scratch_view(device_, query_bytes));
        keep.push_back(scratch_view(device_, key_bytes));
        keep.push_back(scratch_view(device_, query_bytes));
        const auto& q_work = keep[keep.size() - 3].view;
        const auto& k_work = keep[keep.size() - 2].view;
        const auto& gate_work = keep[keep.size() - 1].view;
        ScratchPool::Lease table_buffer(nullptr, ScratchPool::Recycle{});
        if (device_.capturing()) {
            // The captured table is rewritten by one inline update per step (decode_graph); a layer must see the rows it was
            // captured for: same slots, dense attention, the frontiers of the capture step.
            if (table != (verify_capture_ ? verify_table_host_ : graph_table_host_))
                throw std::runtime_error("nonuniform attention slot during capture");
            ++device_.inventory.slots;
        } else {
            table_buffer = scratch_buffer(device_, table.size() * sizeof(uint32_t), true);
            std::memcpy(table_buffer->mapped, table.data(), table.size() * sizeof(uint32_t));
        }
        const View slot_table{verify_capture_ ? verify_table_->handle :
                                               device_.capturing() ? graph_table_->handle : table_buffer->handle,
                                               0, table.size() * sizeof(uint32_t)};
        const ProtectedAttentionState::Preparation prep{heads, kv_heads, trees ? rows : 0u, rotary, theta, epsilon, trees ? wt::kInTable : 0u};
        const View cache = arena ? View{arena->cache->handle, 0, arena->cache_range}
                                                   : first.cache_view();
        const ProtectedAttentionState::Geometry geometry{heads, kv_heads, rows, 0, list_stride, list_capacity};
        uint32_t count_max = 0;
        for (uint32_t i = 0; i < rows; ++i)
            count_max = std::max(count_max, table[size_t(i) * 4 + 3] == dense_row ? table[size_t(i) * 4] + 1 : list_capacity);
        // The key-head groups of prepare_append_slots append the new token's K/V themselves: one dependent stage fewer.
        const auto folded = first.prepare_->find("prepare_append_slots");
        // prepare_append_qcodes: the query-head groups also rotate and quantise their head once, and attn_split_qcodes starts from those codes
        // instead of every split repeating the work.  Only when the split-K kernels will run (the unsplit kernels read float queries).
        const auto qcodes_prepare = folded ? first.prepare_->find("prepare_append_qcodes") : KernelRef{};
        const bool qcodes = qcodes_prepare &&
                            plan_split_attention(device_, *first.dispatch_, rows, count_max, heads, kv_heads, "attn_split_qcodes").ok;
        if (folded) {
            first.prepare_->bind12({qg, k, q_norm, k_norm, q_work, k_work, gate_work, v, slot_table, cache, first.pages_view(), v});
            first.prepare_->record(device_.commands, 0, qcodes ? qcodes_prepare : folded, prep, heads + kv_heads, rows);
            compute_barrier();
        } else {
            first.prepare_->bind({qg, k, q_norm, k_norm, q_work, k_work, gate_work, attended, slot_table});
            first.prepare_->record(device_.commands, 0, first.prepare_->find("prepare_qkv_slots"), prep, heads + kv_heads, rows);
            compute_barrier();
            first.dispatch_->bind({q_work, k_work, v, cache, first.pages_view(), list_view, gate_work, attended, slot_table});
            first.dispatch_->record(device_.commands, 0, first.dispatch_->find("protected_append_slots"), geometry, kv_heads, rows);
            compute_barrier();
        }
        if (record_split_attention(device_, *first.dispatch_,
                {q_work, k_work, v, cache, first.pages_view(), list_view, gate_work, attended, slot_table}, rows, count_max,
                heads, kv_heads, list_stride, list_capacity, qcodes ? "attn_split_qcodes" : "attn_split", trees ? wt::kInTable : 0u))
            return true;
        if (trees) throw std::logic_error("a draft tree needs the split attention");
        first.dispatch_->bind({q_work, k_work, v, cache, first.pages_view(), list_view, gate_work, attended, slot_table});
        first.dispatch_->record(device_.commands, 0,
                                first.dispatch_->find(rows <= 4 ? "protected_attention_slots_u3" : "protected_attention_slots_u2"),
                                geometry, heads, rows);
        return true;
    }

    FloatOutput attention_impl(std::span<ProtectedAttentionState* const> states,
                               const std::array<PackedOperand, 4>& weights, std::span<const float> input,
                               std::span<const float> q_gain, std::span<const float> k_gain,
                               uint32_t rotary, float theta, float epsilon,
                               std::span<const QsaIndexState* const> indexes,
                               const DeviceRows* resident_input, DeviceRows* resident_output) {
        const std::lock_guard lock(device_.execution);
        const shifter_native::KernelRegion scope(region_, "attention");
        if (states.empty() || indexes.size() != states.size())
            throw std::invalid_argument("invalid attention state list");
        auto& state = *states[0];
        const auto& [q, k, v, out] = weights;
        const auto q_width = state.shape_.heads * 256, kv_width = state.shape_.kv_heads * 256;
        const auto tokens = input_tokens(input, resident_input, q.columns);
        const bool per_token = states.size() > 1;
        const auto window = tokens / uint32_t(states.size());       // rows of each sequence
        if (per_token && (!window || tokens % states.size() || tokens > (device_.wide_decode ? 32u : 16u) ||
                          std::any_of(states.begin(), states.end(), [&](const auto* each) {
                              return !each || &each->device_ != &device_ || each->shape_.heads != state.shape_.heads ||
                                     each->shape_.kv_heads != state.shape_.kv_heads; })))
            throw std::invalid_argument("invalid per-sequence attention batch");
        if (&device_ != &state.device_ || q.rows != q_width * 2 || k.rows != kv_width || v.rows != kv_width ||
            k.columns != q.columns || v.columns != q.columns || out.columns != q_width || out.rows != q.columns ||
            q_gain.size() != 256 || k_gain.size() != 256 || !rotary || rotary > 256 || rotary % 2 ||
            !(theta > 0) || !std::isfinite(theta) || !(epsilon > 0) || !std::isfinite(epsilon))
            throw std::invalid_argument("invalid packed attention layer");
        const auto source = activation_input(input, resident_input, uint64_t(tokens) * q.columns * sizeof(float));
        for (auto* each : states) {
            if (!each->q_norm_) {
                each->q_norm_ = persistent_upload(device_, q_gain.data(), q_gain.size_bytes());
                each->k_norm_ = persistent_upload(device_, k_gain.data(), k_gain.size_bytes());
            }
        }
        if (native_list_) native_note_attention(states, weights, rotary, theta, epsilon, indexes, resident_input, resident_output);
        const View qnorm{state.q_norm_->handle, 0, q_gain.size_bytes()};
        const View knorm{state.k_norm_->handle, 0, k_gain.size_bytes()};
        const auto bytes = [&](uint32_t rows) { return uint64_t(rows) * tokens * sizeof(float); };
        const auto attended = scratch_view(device_, bytes(q_width));
        const std::array<ScratchView, 4> result{scratch_view(device_, bytes(q.rows)), scratch_view(device_, bytes(k.rows)),
            scratch_view(device_, bytes(v.rows)), activation_output(resident_output, bytes(out.rows))};
        std::array<ScratchView, 4> rotations{};
        std::array<Projection, 4> params;
        std::array<bool, 4> prepare{}, fused{}, keep_rotated{};
        std::array<size_t, 4> owners{0, 1, 2, 3};
        std::array<std::array<View, 2>, 4> codes{};
        auto& packed = packed_kernels();
        for (size_t i = 0; i < weights.size(); ++i) {
            const auto& weight = weights[i];
            const auto x = i == 3 ? attended.view : source.view;
            auto rotated = x;
            params[i] = parameters(weight, tokens);
            if (weight.signs >= 0) {
                size_t owner = i;
                if (i != 3) {
                    for (size_t earlier = 0; earlier < i; ++earlier) {
                        if (weights[earlier].signs == weight.signs) {
                            owner = earlier;
                            break;
                        }
                    }
                }
                if (owner == i) {
                    rotations[i] = scratch_view(device_, x.range);
                    prepare[i] = true;
                }
                owners[i] = owner;
                rotated = rotations[owner].view;
            }
            const bool eligible = weight.signs >= 0 && use_int8_gemm(params[i]);
            if (weight.signs >= 0) {
                if (owners[i] == i) fused[i] = eligible && fuse_rotation(packed, params[i]);
                else if (!(fused[owners[i]] && eligible)) keep_rotated[owners[i]] = true;
            }
            const bool share = weight.signs >= 0 && owners[i] != i && fused[owners[i]] && eligible;
            auto views = projection_views(weight, params[i], x, rotated, result[i].view,
                                          share ? &codes[owners[i]] : nullptr);
            if (weight.signs >= 0 && owners[i] == i && fused[i]) codes[i] = {views[6], views[7]};
            packed.bind(views, i);
        }
        if (resident_output) resident_output->update_bf16 = false;
        {
            std::array<bool, 4> bf16_output{false, false, false, false};
            choose_code_layout(params, owners, fused, bf16_output);
        }
        device_.begin();
        if (resident_input || resident_output) compute_barrier();
        for (size_t i = 0; i < 3; ++i)
            if (prepare[i]) record_rotation(packed, i, params[i], fused[i], keep_rotated[i]);
        compute_barrier();
        // Slot preparation reads Q/G and K only. V joins at the append barrier.
        const bool defer_v = device_.capturing() && device_.inventory.overlap && tokens == 1;
        for (size_t i = 0; i < (defer_v ? 2u : 3u); ++i)
            record_projection(packed, i, params[i], fused[owners[i]] && use_int8_gemm(params[i]));
        compute_barrier();
        if (defer_v) {
            record_projection(packed, 2, params[2], fused[owners[2]] && use_int8_gemm(params[2]));
            ++device_.inventory.independent;
        }
        std::vector<std::array<ScratchView, 7>> attention_work;
        std::vector<ScratchView> slot_work;
        if (verify_capture_) {
            if (per_token || indexes[0] ||
                !record_slot_attention(states, indexes, rotary, theta, epsilon, result[0].view, result[1].view,
                                       result[2].view, qnorm, knorm, attended.view, slot_work, tokens))
                throw std::logic_error("verification capture requires one dense attention sequence");
        } else if ((tokens == states.size() || per_token) &&
            record_slot_attention(states, indexes, rotary, theta, epsilon, result[0].view, result[1].view, result[2].view,
                                  qnorm, knorm, attended.view, slot_work, 0, window)) {
            // recorded: prepare, append and attention of every row in three dispatches
        } else if (!per_token) {
            attention_work.push_back(state.record_projected(tokens, rotary, theta, epsilon,
                {result[0].view, result[1].view, result[2].view, qnorm, knorm, attended.view}, indexes[0]));
        } else {
            const auto row = [window](View view, uint32_t index, uint64_t bytes) {
                bytes *= window;
                view.offset += index * bytes;
                view.range = bytes;
                return view;
            };
            for (uint32_t i = 0; i < states.size(); ++i) {
                const View own_q{states[i]->q_norm_->handle, 0, q_gain.size_bytes()};
                const View own_k{states[i]->k_norm_->handle, 0, k_gain.size_bytes()};
                attention_work.push_back(states[i]->record_projected(window, rotary, theta, epsilon,
                    {row(result[0].view, i, q.rows * sizeof(float)), row(result[1].view, i, k.rows * sizeof(float)),
                     row(result[2].view, i, v.rows * sizeof(float)), own_q, own_k,
                     row(attended.view, i, q_width * sizeof(float))}, indexes[i]));
            }
        }
        compute_barrier();
        if (prepare[3]) {
            record_rotation(packed, 3, params[3], fused[3], false);
            compute_barrier();
        }
        record_projection(packed, 3, params[3], fused[3], false);
        for (size_t i = 1; i < states.size(); ++i) states[i]->shape_.frontier += window;
        state.finish(window, resident_output != nullptr);
        if (resident_output) return {};
        const auto* data = static_cast<const float*>(result[3].buffer->mapped);
        return {data, data + size_t(tokens) * out.rows};
    }

    FloatOutput expert(const PackedOperand& gate,
                              const PackedOperand& up, const PackedOperand& down,
                              std::span<const float> input) {
        const std::lock_guard lock(device_.execution);
        const auto tokens = token_count(input, gate.columns);
        const auto g = parameters(gate, tokens), u = parameters(up, tokens), d = parameters(down, tokens);
        if (gate.columns != up.columns || gate.rows != up.rows || gate.rows != down.columns ||
            gate.signs != up.signs || gate.rows > 32768)
            throw std::invalid_argument("incompatible expert gate, up or down projections");
        const auto input_bytes = uint64_t(input.size()) * sizeof(float);
        const auto hidden_bytes = uint64_t(tokens) * gate.rows * sizeof(float);
        const auto output_bytes = uint64_t(tokens) * down.rows * sizeof(float);
        if (std::max({input_bytes, hidden_bytes, output_bytes}) > max_operand ||
            (uint64_t(d.columns) * tokens + 127) / 128 > max_groups_x)
            throw std::invalid_argument("expert intermediates exceed device limits");
        Buffer source(device_, input_bytes, Place::host), gate_rows(device_, hidden_bytes, Place::card), up_rows(device_, hidden_bytes, Place::card),
               activation(device_, hidden_bytes, Place::card), output(device_, output_bytes, Place::host);
        std::optional<Buffer> input_rot, down_rot;
        if (gate.signs >= 0) input_rot.emplace(device_, input_bytes, Place::card);
        if (down.signs >= 0) down_rot.emplace(device_, hidden_bytes, Place::card);
        std::memcpy(source.mapped, input.data(), input_bytes);
        const View x{source.handle, 0, input_bytes};
        const View xr{gate.signs >= 0 ? input_rot->handle : source.handle, 0, input_bytes};
        const View gy{gate_rows.handle, 0, hidden_bytes}, uy{up_rows.handle, 0, hidden_bytes};
        const View a{activation.handle, 0, hidden_bytes};
        const View ar{down.signs >= 0 ? down_rot->handle : activation.handle, 0, hidden_bytes};
        auto& dispatch = packed_kernels();
        dispatch.bind(projection_views(gate, g, x, xr, gy), 0);
        dispatch.bind(projection_views(up, u, x, xr, uy), 1);
        dispatch.bind({x, x, x, gy, uy, a, x, x, x}, 2);
        dispatch.bind(projection_views(down, d, a, ar, {output.handle, 0, output_bytes}), 3);
        device_.begin();
        if (gate.signs >= 0) {
            dispatch.record(device_.commands, 0, dispatch.prepare, g, gate.columns / 512, tokens);
            compute_barrier();
        }
        record_projection(dispatch, 0, g);
        record_projection(dispatch, 1, u);
        compute_barrier();
        dispatch.record(device_.commands, 2, dispatch.swiglu, d, (d.columns * tokens + 127) / 128, 1);
        compute_barrier();
        if (down.signs >= 0) {
            dispatch.record(device_.commands, 3, dispatch.prepare, d, down.columns / 512, tokens);
            compute_barrier();
        }
        record_projection(dispatch, 3, d);
        return finish(output, output_bytes);
    }

    uint64_t moe_pack_bytes(uint32_t experts, const std::array<PackedOperand, 3>& routed,
                            const std::array<PackedOperand, 3>& shared) const {
        return aligned(plan_moe_pack(experts, routed, shared).second, 256) + router_plane_bytes;
    }

    FloatOutput moe_decode(size_t gate_weights,
                                 size_t shared_gate_weights, uint32_t expert_count,
                                 const std::array<PackedOperand, 3>& routed,
                                 const std::array<PackedOperand, 3>& shared,
                                 std::span<const float> input, const DeviceRows* resident_input = nullptr,
                                 DeviceRows* resident_output = nullptr, bool a8 = false,
                                 const std::optional<PackedOperand>& prefetch = std::nullopt,
                                 bool offload_decode = false) {
        const std::lock_guard lock(device_.execution);
        const shifter_native::KernelRegion scope(region_, "experts");
        struct Geometry {
            uint32_t width, experts, tokens, expert_tiles, packed_routes;
            uint32_t prefill_directory{}, job_capacity{};
        };
        constexpr uint32_t paths = 8;
        if (resident_output) resident_output->update_bf16 = false;
        const auto tokens = input_tokens(input, resident_input, routed[0].columns);
        Geometry geometry{routed[0].columns, expert_count, tokens, (routed[0].rows + 63) / 64, 0};
        if (expert_count < paths || expert_count > 256 || shared[0].columns != geometry.width ||
            tokens > max_groups ||
            (uint64_t(tokens) * geometry.width + 127) / 128 > max_groups_x)
            throw std::invalid_argument("invalid A16 MoE dimensions");

        const bool host_experts = std::any_of(routed.begin(), routed.end(), [&](const auto& operand) {
            return host_placed(operand.weights) || host_placed(operand.scales);
        });
        const bool use_cpu_misses = (cpu_experts_enabled_ || (limited() && !store_.gather_ok)) && shifter_native::cpu_decode::accelerated() &&
            tables_;
        bool gpu_misses = !use_cpu_misses && gpu_expert_misses_ && tokens * paths <= expert_cache_quota_;   // an upper bound under residency
        const bool cpu_experts = host_experts && offload_decode && tokens <= 8 &&
            (gpu_misses || use_cpu_misses) &&
            std::all_of(routed.begin(), routed.end(), [&](const auto& operand) {
                return operand.bits != 16 && host_placed(operand.weights) && host_placed(operand.scales);
            });
        if (device_.wide_decode && host_experts) throw std::logic_error("wide verification needs resident experts");
        if (!host_experts && resident_input && resident_output && tokens <= decode_rows() &&
            moe_fused_eligible(routed, shared, expert_count)) {
            if (auto* fused = moe_fused_kernels())
                return moe_decode_fused(*fused, gate_weights, shared_gate_weights, expert_count, routed, shared, tokens,
                                        *resident_input, *resident_output, prefetch ? &*prefetch : nullptr);
        }
        struct StageScope {
            const StagedWeights*& active;
            StagedWeights weights;
            ~StageScope() { if (!weights.empty()) active = nullptr; }
        } stage{staged_weights_, {}};
        ExpertSlotCache* expert_cache = nullptr;
        if (cpu_experts && expert_cache_quota_) {
            expert_cache = &expert_slot_cache(routed, expert_count);
            staged_weights_ = &expert_cache->planes;
            if ((!limited() || store_.gather_ok) && tokens == 1 && expert_cache->transient >= paths) {
                // With a mailbox the current router decides whether to
                // wake the CPU. Earlier visits do not restrict eligibility.
                const bool use_cpu = mailbox_enabled_ ? mailbox_cpu_misses_ != 0
                                                       : miss_rule_.decode_visits != 0;
                gpu_misses = gpu_misses || !use_cpu;
            }
        }
        struct ResetWeightView {
            const StagedWeights*& active;
            ~ResetWeightView() { active = nullptr; }
        } reset_weight_view{staged_weights_};
        if (!consistent_decode_ && fused_slots_ && expert_cache && device_.batching && (!limited() || store_.gather_ok) && (gpu_misses || moe_rows_ == 16) &&
            tokens==1 && paths==8 && expert_cache->transient>=8 && resident_input && resident_output &&
            moe_fused_eligible(routed,shared,expert_count)) {
            auto* fused=moe_fused_kernels();
            if (fused && fused->find("moefuse_router_slots") && fused->find("moe_stage") &&
                (gpu_misses || !mailbox_enabled_ || can_use_mailbox(*fused))) {
                // The gather kernel uses 16-byte vectors and one common
                // gate/up stride. Reject a malformed packed checkpoint.
                for (const auto& w : routed) {
                    if (binding_.at(w.weights)[2] != expert_count * w.rows * rows_stride(w) ||
                        binding_.at(w.scales)[2] != expert_count * w.rows * sizeof(uint16_t) ||
                        (w.rows * rows_stride(w)) % 16)
                        throw std::invalid_argument("incompatible fused expert plane");
                }
                auto& c=*expert_cache;
                if (use_cpu_misses && !c.cpu_ready) {
                    drain_routes();
                    // Initialize the compact SIQ lookup tables before the
                    // first timed miss. No expert weight rows are copied.
                    shifter_native::host::ExpertTier::ReadScratch scratch;
                    for (const auto& w : routed) (void)cpu_matrix(w, 0, scratch);
                    c.cpu_ready = true;
                }
                visit_fused_slots(c, routed[0].weights);
                return moe_decode_fused(*fused,gate_weights,shared_gate_weights,expert_count,routed,shared,tokens,
                    *resident_input,*resident_output,prefetch ? &*prefetch : nullptr,true, !gpu_misses);
            }
        }
        // D67: a prefill-sized block reads the same banks through the lane twins of the sg16 GEMMs: convert before anything is recorded
        if (lane_store_ && !host_experts && moe_fused_eligible(routed, shared, expert_count))
            if (auto* fused = moe_fused_kernels()) lane_layer(*fused, expert_count, routed);
        binding_mlp_ = false;
        const uint64_t row_bytes = uint64_t(geometry.width) * sizeof(float), input_bytes = tokens * row_bytes;
        const auto logit_bytes = uint64_t(tokens) * (expert_count + 1) * sizeof(float);
        const auto id_bytes = uint64_t(tokens) * paths * sizeof(uint32_t);
        const auto coeff_bytes = uint64_t(tokens) * (paths + 1) * sizeof(float);
        const auto source = activation_input(input, resident_input, input_bytes);
        const auto output = activation_output(resident_output, input_bytes);
        const auto logits = operand_buffer(logit_bytes);
        const auto ids = operand_buffer(id_bytes, cpu_experts);
        const auto hit_ids = expert_cache ? operand_buffer(id_bytes, true) : ScratchPool::Lease{};
        const auto cpu_input = cpu_experts && !gpu_misses && resident_input ? operand_buffer(input_bytes, true) : ScratchPool::Lease{};
        const auto coeff = operand_buffer(coeff_bytes);
        const auto shared_out = operand_buffer(input_bytes);
        const auto x = source.view;
        const View ids_view{ids->handle, 0, id_bytes};
        auto& packed = packed_kernels();
        auto& router = moe_kernels();
        // Rows are sorted by expert and multiplied together. The other path takes every row of every route by itself (2.7 ms a row
        // on a B70), which only a decode step is short enough for.
        const bool legacy_grouped = packed.routed_tiled && tokens >= grouped_from &&
            std::all_of(routed.begin(), routed.end(), [](const auto& w) {
                return w.bits != 16 && w.columns % 4 == 0;
            }) &&
            expert_count <= max_groups;
        const bool legacy_grouped_a8 = a8 && legacy_grouped && packed.routed_a8 &&
            std::all_of(routed.begin(), routed.end(), [](const auto& w) { return w.columns % 128 == 0; });
        // Prefill-sized routed experts: 128-token jobs, fused pack + grouped GEMMs with SwiGLU/bf16 epilogues (SIQ3.50 or
        // SIQ4.25 gate/up, SQ4 down, K = 2048 / 512, rotated activations shared by gate and up).
        const bool portable_grouped = a8 && tokens >= grouped_from;
        const bool fast_moe = (legacy_grouped_a8 || portable_grouped) && grouped_moe_eligible(packed, router, routed, shared, expert_count, !cpu_experts) &&
            uint64_t(tokens) * paths <= (uint64_t(1) << 20);
        runs_.ran("experts", cpu_experts ? "CPU and GPU" : fast_moe ? "grouped matrix" : "general",
                  cpu_experts ? "the CPU computes experts that are not in VRAM" : fast_moe ? nullptr :
                  !moe_fused_eligible(routed, shared, expert_count) ? "no kernel for these weight formats or sizes" :
                  host_experts ? "the expert weights are in RAM" :
                  tokens <= decode_rows() ? "this step or device has no fused kernel" :
                  !a8 ? "INT8 activations are off" : "this chunk or device has no matrix kernel",
                  routed[0].bits, routed[2].bits, shared[0].bits);
        const auto split_prefill = split_prefill_bank(routed, fast_moe && host_experts && !cpu_experts &&
                                                             direct_prefill_enabled(device_.upload.enabled()));
        const auto uploaded = host_experts && !cpu_experts && tokens > 8
            ? upload_prefill_bank(routed, split_prefill, tokens, false, fast_moe) : UploadScope{};
        if (host_experts && !cpu_experts && !uploaded) allocate_prefill_weights(routed, stage.weights);
        const bool grouped = (fast_moe || legacy_grouped);
        const bool grouped_a8 = (fast_moe || legacy_grouped_a8);
        const bool packed_output = grouped_a8;
        geometry.packed_routes = grouped_a8;
        if (fast_moe) {
            const uint32_t tile = 128;
            geometry.expert_tiles = (routed[0].rows + tile - 1) / tile;
            if (packed.find("sg16_moe_pair_b" + std::to_string(routed[0].bits)) &&
                routed[0].book == routed[1].book && routed[0].second_book == routed[1].second_book)
                geometry.expert_tiles *= 2;
        }
        // The shared expert's down GEMM stores bf16 (the join rounds the shared value to bf16 first, so nothing changes numerically).
        const bool shared_bf16 = [&] {
            if ((!fast_moe) || !router.find("moe_join8_sbf16") || !packed.find("project_i8_gemm_bf16") ||
                shared[2].signs < 0 || geometry.width % 8)
                return false;
            const auto down = parameters(shared[2], tokens);
            return use_int8_gemm(down) && down.rows % 8 == 0 && down.output_stride % 8 == 0 && down.output_offset % 8 == 0;
        }();
        const auto routed_bytes = paths * input_bytes / (packed_output ? 2 : 1);
        const auto routed_out = operand_buffer(routed_bytes, cpu_experts);
        constexpr size_t quant_set = 8, a8_set = 11;
        constexpr uint64_t metadata_words = 66;
        constexpr uint64_t group_count_bytes = 256 * sizeof(uint32_t);
        const uint64_t dispatch_bytes = (fast_moe ? 4 : 2) * sizeof(Groups);
        const auto job_tokens = fast_moe ? 128 : 64;
        const auto max_jobs = (tokens * paths + job_tokens - 1) / job_tokens + expert_count;
        const uint64_t group_bytes = group_count_bytes * (tokens + 1) +
            (grouped_a8 ? max_jobs * sizeof(uint32_t) : 0);
        const auto directory_bytes = fast_moe ? expert_count * sizeof(uint32_t) : 0;
        if (split_prefill) {
            geometry.prefill_directory = uint32_t(group_bytes / sizeof(uint32_t));
            geometry.job_capacity = max_jobs;
        }
        const auto groups = grouped ? operand_buffer(group_bytes + directory_bytes) : ScratchPool::Lease{};
        // Pooled, so a queued batch keeps it alive until its work has finished.
        const auto indirect = grouped_a8 ? scratch_buffer(device_, dispatch_bytes) : ScratchPool::Lease{};
        View route_map = hit_ids ?
            View{hit_ids->handle, 0, id_bytes} : ids_view;
        if (grouped) {
            route_map = {groups->handle, 0, group_bytes + directory_bytes};
            const View jobs = indirect ? View{indirect->handle, 0, dispatch_bytes} : x;
            router.bind({ids_view, route_map, jobs, x, x, x, x, x, x}, 1);
        }
        router.bind({view(gate_weights, expert_count * row_bytes), view(shared_gate_weights, row_bytes), x,
                     {logits->handle, 0, logit_bytes}, ids_view, {coeff->handle, 0, coeff_bytes},
                     {routed_out->handle, 0, routed_bytes}, {shared_out->handle, 0, input_bytes},
                     output.view});

        struct ExpertChain {
            size_t first_set;
            uint32_t rows;
            bool separate_up_rotation;
            bool use_grouped;
            bool use_a8;
            bool shared_activation_quant;
            std::array<Projection, 3> params;
            std::array<ScratchPool::Lease, 6> scratch;
            std::array<ScratchView, 6> quantized;
            // Dense (shared expert) chains: which rotations also produce the INT8 codes of their GEMMs.
            bool fused_gate = false, fused_up = false, fused_down = false, gate_keeps_rotation = false;
            bool up_uses_gate_codes = false;
            bool bf16_output = false;     // the down projection stores bf16 (shared expert feeding moe_join8 SHARED_BF16)
        };
        const auto bind_expert = [&](const std::array<PackedOperand, 3>& weights,
                                     bool uses_routes, std::byte* destination, size_t first_set) {
            const auto& [gate, up, down] = weights;
            if (gate.columns != geometry.width || gate.columns != up.columns ||
                gate.rows != up.rows || gate.rows != down.columns ||
                down.rows != geometry.width || gate.first_row || up.first_row || down.first_row)
                throw std::invalid_argument("incompatible MoE expert weights");
            const uint32_t count = tokens * (uses_routes ? paths : 1);
            ExpertChain chain{first_set, count, up.signs >= 0 && up.signs != gate.signs, uses_routes && grouped,
                              uses_routes && grouped_a8, up.signs == gate.signs,
                              {parameters(gate, count), parameters(up, count),
                                                parameters(down, count)}, {}, {}};
            const auto hidden_size = uint64_t(count) * gate.rows * sizeof(float);
            if (gate.signs >= 0) chain.scratch[0] = operand_buffer(input_bytes);
            for (size_t i = 1; i <= 3; ++i) chain.scratch[i] = operand_buffer(hidden_size);
            if (down.signs >= 0) chain.scratch[4] = operand_buffer(hidden_size);
            if (chain.separate_up_rotation) chain.scratch[5] = operand_buffer(input_bytes);
            const View xr{gate.signs >= 0 ? chain.scratch[0]->handle : x.base, 0, input_bytes};
            const View xu{chain.separate_up_rotation ? chain.scratch[5]->handle : xr.base, 0, input_bytes};
            const View a{chain.scratch[3]->handle, 0, hidden_size};
            const View g{chain.scratch[1]->handle, 0, hidden_size};
            const View u{chain.scratch[2]->handle, 0, hidden_size};
            const View ar{down.signs >= 0 ? chain.scratch[4]->handle : a.base, 0, hidden_size};
            const std::array<View, 3> sources{x, x, a}, rotations{xr, xu, ar},
                results{g, u, View{destination, 0, count * row_bytes / (chain.use_a8 ? 2 : 1)}};
            const bool dense_chain = !uses_routes;
            chain.bf16_output = dense_chain && shared_bf16;
            if (dense_chain) {
                const auto eligible = [&](size_t i) { return weights[i].signs >= 0 && use_int8_gemm(chain.params[i]); };
                chain.fused_gate = eligible(0) && fuse_rotation(packed, chain.params[0]);
                chain.up_uses_gate_codes = chain.fused_gate && !chain.separate_up_rotation && eligible(1);
                chain.fused_up = chain.separate_up_rotation && eligible(1) && fuse_rotation(packed, chain.params[1]);
                chain.fused_down = eligible(2) && fuse_rotation(packed, chain.params[2]);
                chain.gate_keeps_rotation = chain.fused_gate && !chain.separate_up_rotation && !eligible(1);
            }
            std::array<View, 2> gate_codes{};
            for (size_t i = 0; i < weights.size(); ++i) {
                auto storage = chain.params[i];
                if (uses_routes) {
                    auto full = weights[i];
                    const auto physical_experts = expert_cache
                        ? expert_cache->quota : expert_count;
                    if (full.rows > 524288 / physical_experts)
                        throw std::invalid_argument("routed expert bank exceeds the physical row limit");
                    full.rows *= physical_experts;
                    storage = parameters(full, count);
                    chain.params[i].mapped_rows = (i == 2 ? 3 : 2) + (expert_cache ? 2 : 0);
                }
                auto views = projection_views(weights[i], storage, sources[i], rotations[i], results[i],
                                              i == 1 && chain.up_uses_gate_codes ? &gate_codes : nullptr);
                if (i == 0 && chain.fused_gate) gate_codes = {views[6], views[7]};
                if (uses_routes) views[8] = route_map;
                packed.bind(views, first_set + i);
                if (chain.use_a8) {
                    const auto quant = i == 1 && chain.shared_activation_quant ? 0 : 2 * i;
                    if (quant == 2 * i) {
                        const auto active = i == 2 ? count : tokens;
                        const auto codes = active * uint64_t(weights[i].columns);
                        const auto meta = active * metadata_words * sizeof(float);
                        chain.quantized[quant] = scratch_view(device_, codes);
                        chain.quantized[quant + 1] = scratch_view(device_, meta);
                        auto pack = views;
                        pack[3] = weights[i].signs >= 0 ? rotations[i] : sources[i];
                        pack[4] = chain.quantized[quant].view;
                        pack[5] = chain.quantized[quant + 1].view;
                        packed.bind(pack, quant_set + i);
                    }
                    views[3] = chain.quantized[quant].view;
                    views[4] = chain.quantized[quant + 1].view;
                    packed.bind(views, a8_set + i);
                }
            }
            packed.bind({x, x, x, g, u, a, x, x, x}, first_set + 3);
            return chain;
        };
        const auto record_expert = [&](const ExpertChain& chain) {
            const auto [gate, up, down] = chain.params;
            const auto set = chain.first_set;
            const auto project = [&](size_t slot, const Projection& params) {
                if (!chain.use_a8 && !chain.use_grouped) {
                    const size_t index = slot - set;
                    record_projection(packed, slot, params,
                                      (index == 0 && chain.fused_gate) || (index == 1 && (chain.fused_up || chain.up_uses_gate_codes)) ||
                                      (index == 2 && chain.fused_down),
                                      index == 2 && chain.bf16_output);
                    return;
                }
                if (chain.use_a8) {
                    const auto offset = params.mapped_rows == 3 ? sizeof(Groups) : 0;
                    packed.record_counted(device_.commands, a8_set + slot - set, packed.routed_a8, params, indirect->handle + offset);
                } else if (chain.use_grouped)
                    packed.record(device_.commands, slot, packed.routed_tiled, params, (params.rows + 63) / 64,
                                  (tokens + 15) / 16, expert_count);
                else
                    record_projection(packed, slot, params);
            };
            // Gate/up inputs are shared by all eight paths of a token.
            auto gate_rotation = gate, up_rotation = up;
            gate_rotation.tokens = up_rotation.tokens = tokens;
            if (gate.uses_signs) record_rotation(packed, set, gate_rotation, chain.fused_gate, chain.gate_keeps_rotation);
            if (chain.separate_up_rotation) record_rotation(packed, set + 1, up_rotation, chain.fused_up, false);
            if (gate.uses_signs || chain.separate_up_rotation)
                compute_barrier();
            if (chain.use_a8) {
                packed.record(device_.commands, quant_set, packed.prepare_a8, gate, 1, tokens);
                if (!chain.shared_activation_quant)
                    packed.record(device_.commands, quant_set + 1, packed.prepare_a8, up, 1, tokens);
                compute_barrier();
            }
            project(set, gate);
            project(set + 1, up);
            compute_barrier();
            packed.record(device_.commands, set + 3, packed.swiglu, down,
                          (down.columns * chain.rows + 127) / 128, 1);
            compute_barrier();
            if (down.uses_signs) {
                record_rotation(packed, set + 2, down, chain.fused_down, false);
                compute_barrier();
            }
            if (chain.use_a8) {
                packed.record(device_.commands, quant_set + 2, packed.prepare_a8, down, 1, chain.rows);
                compute_barrier();
            }
            project(set + 2, down);
        };
        struct FastRouted {
            Projection pack_gate, pack_down;
            std::array<Projection, 3> gemm;
            std::array<std::array<View, 12>, 3> staged_views, resident_views;
            ScratchPool::Lease gate_out, activated;
            ScratchView codes_gate, meta_gate, codes_down, meta_down;
            KernelRef gate_kernel{}, up_kernel{}, down_kernel{};
            std::array<KernelRef, 3> staged_kernels{};      // of the bank in host memory's staging bank, where it is not the resident one
            struct LaneBank { KernelRef convert; View bank, book; uint32_t blocks, expert_blocks; };
            std::vector<LaneBank> stage_lanes;                 // staged planes whose kernel reads lanes: converted in place first
        };
        constexpr size_t fast_pack_gate_set = 8, fast_pack_down_set = 9, fast_gate_set = 11, fast_up_set = 12,
                         fast_down_set = 13;
        const auto bind_routed_fast = [&]() {
            const auto& [gate, up, down] = routed;
            const uint32_t count = tokens * paths;
            if (gate.first_row || up.first_row || down.first_row || gate.rows != up.rows)
                throw std::invalid_argument("incompatible MoE expert weights");
            FastRouted fast;
            fast.pack_gate = parameters(gate, tokens);
            fast.pack_down = parameters(down, count, true);
            fast.gemm = {parameters(gate, count, true), parameters(up, count, true), parameters(down, count, true)};
            fast.gemm[0].mapped_rows = 5;
            fast.gemm[1].mapped_rows = 4;
            fast.gemm[2].mapped_rows = 3;
            const auto suffix = std::to_string(gate.bits);
            fast.gate_kernel = packed.find("moe_gemm_gate_b" + suffix);
            fast.up_kernel = packed.find("moe_gemm_up_b" + suffix);
            fast.down_kernel = packed.find("moe_gemm_down_b" + std::to_string(down.bits));
            const uint32_t staged_experts = split_prefill ? split_prefill.misses : expert_count;
            for (size_t i = 0; host_experts && i < 3; ++i) {
                const auto& w = routed[i];
                if (i < 2 ? w.bits == 14 || w.bits == 17 : w.bits == 4) continue;      // a kernel reads the checkpoint's rows
                auto* fused = moe_fused_kernels();
                if (!fused) throw std::logic_error("staged expert lanes need the fused expert kernels");
                const auto shape = lane_shape(*fused, expert_count, routed);
                const uint32_t blocks = w.rows / 16;
                const auto bank = view(w.weights, uint64_t(staged_experts) * w.rows * shape.row_bytes[i]);
                fast.stage_lanes.push_back({fused->find(shape.kernel[i]), bank, shifter_lanes::signed_book(w.bits)
                    ? view(static_cast<size_t>(w.book), moe_book_bytes(w.bits)) : bank, staged_experts * blocks, blocks});
            }
            const uint64_t hidden_bytes = uint64_t(count) * gate.rows * 2;   // bf16 pairs [assignment][rows]
            if (geometry.expert_tiles == 2 * (gate.rows / 128)) {
                fast.gate_kernel = packed.find("sg16_moe_pair_b" + suffix);
                fast.up_kernel = nullptr;
            } else fast.gate_out = operand_buffer(hidden_bytes);
            fast.staged_kernels = {fast.gate_kernel, fast.up_kernel, fast.down_kernel};
            if (host_experts) {
                const auto lanes = [&](KernelRef& chosen, const std::string& name) {
                    if (const auto found = chosen ? packed.find(name + "_lanes") : nullptr) chosen = found;
                };
                lanes(fast.staged_kernels[0], (fast.up_kernel ? "moe_gemm_gate_b" : "sg16_moe_pair_b") + suffix);
                lanes(fast.staged_kernels[1], "moe_gemm_up_b" + suffix);
                lanes(fast.staged_kernels[2], "moe_gemm_down_b" + std::to_string(down.bits));
            }
            fast.activated = operand_buffer(hidden_bytes);
            fast.codes_gate = scratch_view(device_, uint64_t(tokens) * gate.columns);
            fast.meta_gate = scratch_view(device_, uint64_t(tokens) * metadata_words * sizeof(float));
            fast.codes_down = scratch_view(device_, uint64_t(count) * down.columns);
            fast.meta_down = scratch_view(device_, uint64_t(count) * metadata_words * sizeof(float));
            const View act_view{fast.activated->handle, 0, hidden_bytes};
            const View gate_view{fast.up_kernel ? fast.gate_out->handle : fast.activated->handle, 0, hidden_bytes};
            const auto signs_view = [&](const PackedOperand& w) {
                return view(static_cast<size_t>(w.signs), w.columns);
            };
            packed.bind({x, x, signs_view(gate), x, fast.codes_gate.view, fast.meta_gate.view, x, x, x}, fast_pack_gate_set);
            packed.bind({x, x, signs_view(down), act_view, fast.codes_down.view, fast.meta_down.view, x, x, x},
                        fast_pack_down_set);
            const std::array<View, 3> results{gate_view, act_view,
                View{routed_out->handle, 0, routed_bytes}};
            for (size_t i = 0; i < 3; ++i) {
                auto full = routed[i];
                if (full.rows > 524288 / expert_count)
                    throw std::invalid_argument("routed expert bank exceeds the physical row limit");
                full.rows *= split_prefill ? split_prefill.misses : expert_count;
                auto views = projection_views(routed[i], parameters(full, count, true), x, x, results[i]);
                const bool down_projection = i == 2;
                views[3] = down_projection ? fast.codes_down.view : fast.codes_gate.view;
                views[4] = down_projection ? fast.meta_down.view : fast.meta_gate.view;
                views[5] = results[i];
                views[8] = route_map;
                if (!fast.up_kernel && i < 2) {
                    if (i == 1) continue;
                    auto other = up;
                    other.rows *= split_prefill ? split_prefill.misses : expert_count;
                    const auto rhs = projection_views(up, parameters(other, count, true), x, x, act_view);
                    std::array<View, 12> pair{};
                    std::copy(views.begin(), views.end(), pair.begin());
                    pair[2] = rhs[0];
                    pair[9] = rhs[1];
                    if (split_prefill) {
                        fast.staged_views[0] = pair;
                        auto& resident = fast.resident_views[0];
                        resident = pair;
                        resident[0] = resident_prefill_plane(split_prefill, gate.weights);
                        resident[1] = resident_prefill_plane(split_prefill, gate.scales);
                        resident[2] = resident_prefill_plane(split_prefill, up.weights);
                        resident[9] = resident_prefill_plane(split_prefill, up.scales);
                    } else {
                        packed.bind12(pair, fast_gate_set);
                    }
                    continue;
                }
                if (i == 1) views[2] = gate_view;
                if (split_prefill) {
                    auto& staged = fast.staged_views[i];
                    std::copy(views.begin(), views.end(), staged.begin());
                    staged[9] = staged[10] = staged[11] = staged[0];
                    auto& resident = fast.resident_views[i];
                    resident = staged;
                    resident[0] = resident_prefill_plane(split_prefill, routed[i].weights);
                    resident[1] = resident_prefill_plane(split_prefill, routed[i].scales);
                } else {
                    packed.bind(views, i == 0 ? fast_gate_set : i == 1 ? fast_up_set : fast_down_set);
                }
            }
            return fast;
        };
        const auto record_routed_fast = [&](const FastRouted& fast) {
            const auto dispatch = [&](size_t set, KernelRef chosen, const Projection& params, size_t job_offset, const char* operation) {
                packed.record_counted(device_.commands, set, chosen, params, indirect->handle + job_offset);
            };
            if (!fast.stage_lanes.empty()) {
                struct LaneArgs { uint32_t blocks, flags, route_base, copy_router, expert_words, expert_blocks; };
                auto& fused = *moe_fused_kernels();
                const uint32_t stride = prefill_bank_expert_stride();
                for (const auto& [convert, bank, book, blocks, expert_blocks] : fast.stage_lanes) {
                    fused.bind12({bank, book, bank, bank, bank, bank, bank, bank, bank, bank, bank, bank}, 2);
                    fused.record(device_.commands, 2, convert, LaneArgs{blocks, 0, 0, 0, stride / 4, stride ? expert_blocks : 0},
                                 std::min(blocks, 4096u), (blocks + 4095) / 4096);
                }
                compute_barrier();
            }
            const auto gemm = [&](size_t plane, size_t set, KernelRef chosen, size_t job_offset, const char* operation) {
                auto params = fast.gemm[plane];
                if (split_prefill) {
                    params.row_offset = geometry.prefill_directory;
                    params.output_offset = mapped_prefill_weights | resident_prefill_weights | max_jobs;
                    packed.bind12(fast.resident_views[plane], set);
                    dispatch(set, chosen, params, job_offset + 2 * sizeof(Groups), operation);
                    params.output_offset = mapped_prefill_weights;
                    packed.bind12(fast.staged_views[plane], set);
                }
                // The block ring's slot pitch replaces the mode on the bank dispatch (D61: the SYCL kernels take the mode from the
                // kernel and read a value above 255 as the expert stride).
                if (const auto stride = prefill_bank_expert_stride()) params.mapped_rows = stride;
                dispatch(set, fast.staged_kernels[plane], params, job_offset, operation);
                // The two banks write disjoint routes. Both complete
                // before the next projection consumes this output.
                compute_barrier();
            };
            packed.record(device_.commands, fast_pack_gate_set, packed.find("moe_pack_gate"), fast.pack_gate,
                          (tokens + 3) / 4, 1);
            compute_barrier();
            gemm(0, fast_gate_set, fast.gate_kernel, 0, "gate");
            if (fast.up_kernel) gemm(1, fast_up_set, fast.up_kernel, 0, "up");
            packed.record(device_.commands, fast_pack_down_set, packed.find("moe_pack_down"), fast.pack_down,
                          (tokens * paths + 3) / 4, 1);
            compute_barrier();
            gemm(2, fast_down_set, fast.down_kernel, sizeof(Groups), "down");
        };
        FastRouted fast_chain;
        if (fast_moe) fast_chain = bind_routed_fast();
        const auto routed_chain = (cpu_experts && !expert_cache) || fast_moe ? ExpertChain{}
            : bind_expert(routed, true, routed_out->handle, 0);
        const auto shared_chain = bind_expert(shared, false, shared_out->handle, 4);
        device_.begin();
        prepare_prefill_weights(routed[0].weights, stage.weights, tokens > 8, split_prefill);
        if (split_prefill)
            device_.commands->write(groups->handle + group_bytes, split_prefill.directory.data(), directory_bytes);
        if (grouped) {
            device_.commands->fill(groups->handle, group_count_bytes);
            if (indirect) device_.commands->fill(indirect->handle, dispatch_bytes);
            device_.order();
        }
        if (resident_input || resident_output) compute_barrier();
        if (router.tiled && tokens >= kDenseGemmTokens) {
            if (tokens >= 2048 && router.find("moe_logits_gemm_b96"))
                router.record(device_.commands, 0, router.find("moe_logits_gemm_b96"), geometry,
                              ((expert_count + 1 + 95) / 96) * ((tokens + 127) / 128), 1);
            else {
                const uint32_t token_tile = 64;
                router.record(device_.commands, 0, router.tiled, geometry,
                              ((expert_count + 1 + 63) / 64) * ((tokens + token_tile - 1) / token_tile), 1);
            }
        }
        else
            router.record(device_.commands, 0, router.prepare, geometry, expert_count + 1, tokens);
        compute_barrier();
        if (const auto top8 = router.find("moe_top8w"); top8)
            router.record(device_.commands, 0, top8, geometry, (tokens + 3) / 4, 1);   // one wave per token
        else
            router.record(device_.commands, 0, router.project, geometry, tokens, 1);
        compute_barrier();
        if (grouped) {
            router.record(device_.commands, 1, router.select, geometry, (tokens * paths + 127) / 128, 1);
            compute_barrier();
        }
        if (grouped_a8) {
            router.record(device_.commands, 1, fast_moe ? router.find("moe_fast_jobs") : router.narrow, geometry,
                          fast_moe ? (split_prefill ? 2 : 1) : (expert_count + 127) / 128, 1);
            device_.order();
        }
        // Retain a small route sample from the latest prompt chunk. The
        // first decode readback already waits for all preceding writes.
        if (host_experts && !offload_decode && tokens > 1 && (gpu_expert_misses_ || limited())) {
            const unsigned n = std::min<unsigned>(tokens, prompt_tail_) * paths;
            const uint64_t bytes = sizeof(uint32_t) * n;
            auto sample = operand_buffer(bytes, true);
            device_.order();
            Region copy{id_bytes - bytes, 0, bytes};
            device_.commands->copy(sample->handle, ids->handle, &copy, 1);
            device_.order();
            prompt_routes_.insert_or_assign(routed[0].weights, PromptRoutes{std::move(sample), n});
        }
        if (cpu_input) {
            device_.order();
            const Region copy{x.offset, 0, input_bytes};
            device_.commands->copy(cpu_input->handle, x.base, &copy, 1);
        }
        if (!cpu_experts) {
            if (fast_moe) record_routed_fast(fast_chain);
            else record_expert(routed_chain);
        }
        record_expert(shared_chain);
        if (cpu_experts) {
            device_.order();
            // Short offload waits recur at each layer. Avoid sleeping the CPU between
            // consecutive submissions on Xe2, but always complete the submission.
            if (tokens==1 && device_.recording) {
                auto index=device_.slot;
                device_.kick();
                const auto limit=std::chrono::steady_clock::now()+std::chrono::microseconds(600);
                while (device_.in_flight[index] &&
                       !device_.done[index].ready() &&
                       std::chrono::steady_clock::now()<limit) Device::cpu_relax();
            }
            device_.submit();
            const auto* activations = cpu_input ? static_cast<const float*>(cpu_input->mapped) : input.data();
            const auto* routes = static_cast<const uint32_t*>(ids->mapped);
            ScratchPool::Lease miss_buffer, kept_rows;
            uint64_t kept_routes = 0;               // computed by earlier parts of this window
            std::array<bool, 64> misses{};
            namespace policy = shifter_native::expert_policy;
            using Window = policy::Window;
            Window::Mask missing_mask=0, host_mask=0;
            std::vector<uint32_t> needed_misses;
            uint32_t hits = 0;
            // The routed input is already host-visible. Record GPU staging
            // and local work, then consume the host result on this queue.
            shifter_native::experts::schedule_decode(
                [] {},
                [&] {
                    if (expert_cache) {
                        auto* slots = static_cast<uint32_t*>(hit_ids->mapped);
                        const std::span<const uint32_t> selected{routes, tokens * paths};
                        auto& cache = *expert_cache;
                        if (!device_.recording) device_.begin();
                        prepare_slot_visit(cache,routed[0].weights,expert_count);
                        ++cache.epoch;
                        for (auto id : selected) {
                            if (id >= expert_count) throw std::runtime_error("invalid logical expert from router");
                            if (cache.forward[id] >= 0) ++expert_gpu_hits_;
                        }
                        std::vector<int> locations(expert_count);
                        if (residency_.configured()) {
                            for (const auto id : selected)
                                if (cache.forward[id] >= 0) cache.directory.last_used[cache.forward[id]] = cache.epoch;
                        } else if (gpu_misses && selected.size() > cache.transient) {
                            promote_experts(cache, selected);
                        } else {
                            shifter_native::slots::ExpertFlags keep(expert_count);
                            cache.admission.classify(selected, cache.forward, cache.epoch, keep);
                            std::array<uint32_t, 64> admitted;
                            size_t n = 0;
                            bool fill = false;
                            for (auto id : selected) if (keep[id]) {
                                admitted[n++] = id;
                                if (cache.forward[id] < 0) fill = true;
                                else cache.directory.last_used[cache.forward[id]] = cache.epoch;
                            }
                            if (fill) promote_experts(cache, {admitted.data(), n});
                        }
                        std::copy(cache.forward.begin(), cache.forward.end(), locations.begin());
                        for (unsigned i=0;i<selected.size();++i)
                            if (locations[selected[i]]<0) missing_mask |= 1ull<<i;
                        const bool hybrid = !gpu_misses && cache.transient>=selected.size();
                        if ((gpu_misses || hybrid) && cache.transient) {
                            shifter_native::slots::ExpertFlags to_cpu(expert_count);      // the cost model's CPU routes (lowest ids first)
                            if (hybrid && tokens == 1 && selected.size() <= 8) {
                                auto assigned = miss_rule_.decode_routes(selected, missing_mask, mailbox_enabled_ ? 1 : -1).cpu;
                                for (; assigned; assigned &= assigned - 1) to_cpu[selected[std::countr_zero(assigned)]] = true;
                            } else if (hybrid) {
                                miss_rule_.choose_cpu_experts(selected, missing_mask, to_cpu);
                            }
                            if (gpu_misses)
                                kept_rows = stage_in_parts(cache, selected, locations, slots, kept_routes, *routed_out,
                                                           routed_bytes, row_bytes, [&] { record_expert(routed_chain); });
                            unsigned n = 0;
                            shifter_native::slots::ExpertFlags cold(expert_count);
                            for (unsigned i = 0; i < selected.size(); ++i) if (const auto id = selected[i];
                                    !(kept_routes >> i & 1) && locations[id] < 0 && !to_cpu[id]) {
                                if (n >= cache.transient) throw std::logic_error("expert staging overflow");
                                locations[id] = cache.stage(n++, id);
                                cold[id] = true;
                            }
                            if (n) copy_experts(cache, cold, locations, true);
                        }
                        for (unsigned i = 0; i < selected.size(); ++i) {
                            if (kept_routes >> i & 1) { slots[i] = UINT32_MAX; continue; }
                            const int slot = locations[selected[i]];
                            misses[i] = slot < 0;
                            if (slot<0) host_mask |= 1ull<<i;
                            slots[i] = slot < 0 ? UINT32_MAX : uint32_t(slot);
                            if (slot >= 0) ++hits;
                            else needed_misses.push_back(selected[i]);
                        }
                        const bool reported = fused_slots_ && device_.batching && tokens == 1 && selected.size()==8;
                        if (residency_.filled() && !reported)
                            for (auto id : selected) step_routes_.push_back({residency_.layer_of(cache.key), int(id), 1});
                        if (reported) {
                            auto& report = slot_reports_.emplace_back(SlotReport{&cache,false});
                            std::copy_n(selected.begin(),8,report.keys.begin());
                            for (unsigned i = 0; i < 8; ++i) report.locations[i] = locations[report.keys[i]];
                        }
                    }
                },
                [&] {
                    if (hits) {
                        if (!device_.recording) device_.begin();
                        device_.order();
                        record_expert(routed_chain);
                    }
                },
                [&] {
                    if (!gpu_misses && (!expert_cache || !needed_misses.empty())) {
                        device_.kick();
                    }
                    if (!expert_cache) missing_mask=host_mask=~0ull>>(64-tokens*paths);
                    if (gpu_misses && host_mask) throw std::logic_error("invalid expert assignment");
                    unsigned cpu_count = 0;
                    if (host_mask) {
                        if (expert_cache) miss_buffer = operand_buffer(routed_bytes, true);
                        auto* results = static_cast<float*>((miss_buffer ? miss_buffer : routed_out)->mapped);
                        const auto start = std::chrono::steady_clock::now();
                        drain_routes();
                        cpu_count = shifter_native::experts::run_decode_worker(++expert_generation_, missing_mask, host_mask,
                            {routes, size_t(tokens) * paths}, paths, activations, results, geometry.width,
                            [&](const auto& request) { project_cpu_routes(routed, expert_count, request); });
                        cpu_expert_ns_ += std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-start).count();
                    }
                    // CPU stores are finished. The GPU contributions remain stream
                    // ordered and become visible at the barrier before the join.
                    if (kept_rows) {
                        if (!device_.recording) device_.begin();
                        join_parts(*kept_rows, *routed_out, kept_routes, row_bytes);
                    }
                    cpu_expert_routes_ += cpu_count;
                    if (!device_.recording) device_.begin();
                    if (miss_buffer && !needed_misses.empty()) {
                        device_.order();
                        std::array<Region, 64> copies;
                        uint32_t count = 0;
                        for (uint32_t route = 0; route < tokens * paths; ++route)
                            if (misses[route]) copies[count++] = {route * row_bytes, route * row_bytes, row_bytes};
                        device_.commands->copy(routed_out->handle, miss_buffer->handle, copies.data(), count);
                        device_.order();
                    }
                    device_.order();
                });
        }
        compute_barrier();
        if (packed_output && geometry.width % 8 == 0 && router.find("moe_join8")) {
            if (resident_output) resident_output->update_bf16 = false;
            const char* join = shared_bf16 ? ("moe_join8_sbf16")
                                           : ("moe_join8");
            router.record(device_.commands, 0, router.find(join), geometry,
                          (uint64_t(geometry.width) * tokens / 8 + 127) / 128, 1);
        }
        else
            router.record(device_.commands, 0, router.swiglu, geometry, (geometry.width * tokens + 127) / 128, 1);
        if (resident_output) {
            device_.end_region();
            return {};
        }
        return finish(*output.buffer, input_bytes);
    }

    void configure_token_inputs(const std::vector<std::array<uint64_t, 4>>& banks, uint32_t eos, uint32_t order,
                                uint32_t heads, uint32_t vocab, uint32_t width, uint32_t engram_width,
                                const std::vector<uint64_t>& multipliers, const std::vector<int64_t>& offsets,
                                const std::vector<int64_t>& sizes) {
        row_prefetch_worker_.wait();
        row_prefetch_.armed = false;
        const std::lock_guard lock(device_.execution);
        if (banks.size() < 2) throw std::invalid_argument("token inputs need an embedding and Engram shards");
        auto tables = std::make_unique<HostTables>(path_);
        std::vector<HostTables::Bank> shards;
        for (size_t i = 1; i < banks.size(); ++i)
            shards.push_back({banks[i][0], banks[i][1], banks[i][2], banks[i][3]});
        tables->configure({banks[0][0], banks[0][1], banks[0][2], banks[0][3]}, std::move(shards), eos, order, heads,
                          vocab, multipliers, offsets, sizes);
        // A block of 32 columns: 32 bases of 4, 5 or 6 bits and 2 bytes of states, or 32 whole INT8 codes.
        const auto readable = [](uint64_t columns, uint64_t stride) {
            const auto block = columns / 32;
            return stride == block * 18 || stride == block * 22 || stride == block * 26 || stride == block * 32;
        };
        if (!readable(width, tables->embedding().stride) || !readable(engram_width, tables->engram_stride()))
            throw std::invalid_argument("token tables are not SQ4, SQ5, SQ6 or SQ8 rows of the expected width");
        tables_ = std::move(tables);
        embedding_width_ = width;
        engram_width_ = engram_width;
    }

    // Makes the file-backed embedding and Engram tables resident in the page cache (see HostTables::warm); returns the bytes read.
    uint64_t warm_token_tables() {
        row_prefetch_worker_.wait();
        if (!tables_ || !tables_->configured()) return 0;
        return tables_->warm();
    }

    void hold_token_tables() {
        row_prefetch_worker_.wait();
        if (!tables_ || !tables_->configured()) throw std::runtime_error("token inputs are not configured");
        tables_->hold();
    }

    // Reads the rows of a verification window (at most 32 tokens) on a helper thread, so the model-file reads overlap the host's
    // other launch work of the step (the deferred restore); the next token_inputs call with the same history and the same tokens, or the first
    // of them, uses them (a row depends only on the tokens in front of it).
    // It takes no device lock: the helper touches only the host tables.
    void prefetch_token_rows(const std::vector<int64_t>& tokens, const std::vector<int64_t>& history) {
        row_prefetch_worker_.wait();
        row_prefetch_.armed = false;
        if (!tables_ || !tables_->configured() || tokens.empty() || tokens.size() > 32) return;
        const uint64_t count = tokens.size(), slots = tables_->slots();
        const auto embedding_stride = tables_->embedding().stride, engram_stride = tables_->engram_stride();
        auto& read = row_prefetch_;
        read.tokens = tokens;
        read.history = history;
        read.next.clear();
        read.embedding_rows.assign(aligned(count * embedding_stride, 4), 0);
        read.embedding_gains.assign(count, 0);
        read.engram_rows.assign(aligned(count * slots * engram_stride, 4), 0);
        read.engram_gains.assign(count * slots, 0);
        read.error = nullptr;
        read.armed = true;
        row_prefetch_worker_.start([this] {
            auto& job = row_prefetch_;
            try {
                job.next = tables_->gather(job.tokens, job.history, job.embedding_rows.data(), job.embedding_gains.data(),
                                           job.engram_rows.data(), job.engram_gains.data(), true);
            } catch (...) {
                job.error = std::current_exception();
            }
        });
    }

    // Embedding rows -> `residual` ([tokens][streams][width]) and Engram rows -> `ngrams`
    // ([tokens][slots * engram_width]), decoded on the device from the packed rows the host copies.
    std::vector<int64_t> token_inputs(const std::vector<int64_t>& tokens,
                                      const std::vector<int64_t>& history, DeviceRows& residual, DeviceRows& ngrams,
                                      uint32_t streams, bool verify = false) {
        const std::lock_guard lock(device_.execution);
        if (!tables_ || !tables_->configured()) throw std::runtime_error("token inputs are not configured");
        const uint64_t count = tokens.size(), slots = tables_->slots();
        if (!count || residual.owner != &device_ || ngrams.owner != &device_ || !streams ||
            residual.buffer->capacity < count * streams * embedding_width_ * sizeof(float) ||
            ngrams.buffer->capacity < count * slots * engram_width_ * sizeof(float))
            throw std::invalid_argument("invalid token input operands");
        const auto embedding_stride = tables_->embedding().stride, engram_stride = tables_->engram_stride();
        const auto embedding_rows = scratch_buffer(device_, aligned(count * embedding_stride, 4), true);
        const auto embedding_gains = scratch_buffer(device_, count * 4, true);
        const auto engram_rows = scratch_buffer(device_, aligned(count * slots * engram_stride, 4), true);
        const auto engram_gains = scratch_buffer(device_, count * slots * 4, true);
        std::vector<int64_t> next;
        bool prefetched = false;
        if (verify && row_prefetch_.armed) {
            row_prefetch_worker_.wait();
            row_prefetch_.armed = false;
            auto& read = row_prefetch_;
            if (!read.error && read.tokens.size() >= count && std::equal(tokens.begin(), tokens.end(), read.tokens.begin()) && read.history == history) {
                std::memcpy(embedding_rows->mapped, read.embedding_rows.data(), count * embedding_stride);
                std::memcpy(embedding_gains->mapped, read.embedding_gains.data(), count * 4);
                std::memcpy(engram_rows->mapped, read.engram_rows.data(), count * slots * engram_stride);
                std::memcpy(engram_gains->mapped, read.engram_gains.data(), count * slots * 4);
                next = read.tokens.size() == count ? std::move(read.next) : tables_->history_after(tokens, history);
                prefetched = true;
            }
        }
        if (!prefetched)
            next = tables_->gather(tokens, history, static_cast<uint8_t*>(embedding_rows->mapped),
                                   static_cast<uint32_t*>(embedding_gains->mapped),
                                   static_cast<uint8_t*>(engram_rows->mapped),
                                   static_cast<uint32_t*>(engram_gains->mapped), verify && tokens.size() <= decode_rows());
        record_token_decode(embedding_rows, embedding_gains, engram_rows, engram_gains, residual, ngrams,
                            uint32_t(count), streams);
        return next;
    }

    // Positions of a prompt with images (rope_position of attn_common.h): [cells][3] = t, h, w. Kept in host memory: a chunk reads it once a layer.
    struct RopeAxes {
        std::unique_ptr<Buffer> buffer;
        View view;
    };
    std::shared_ptr<RopeAxes> create_rope_axes(std::span<const int32_t> positions) {
        if (positions.empty() || positions.size() % 3) throw std::invalid_argument("rope positions need three axes a cell");
        const std::lock_guard lock(device_.execution);
        const uint64_t bytes = (positions.size() + 1) * sizeof(int32_t);
        auto buffer = storage_buffer(device_, bytes, true);
        auto* words = static_cast<uint32_t*>(buffer->mapped);
        words[0] = uint32_t(positions.size() / 3);
        std::memcpy(words + 1, positions.data(), positions.size_bytes());
        auto axes = std::make_shared<RopeAxes>(RopeAxes{std::move(buffer), {}});
        axes->view = {axes->buffer->handle, 0, bytes};
        return axes;
    }
    // For the passes recorded until the next call; null for text. The caller keeps `axes` until those passes have completed.
    void use_rope_axes(const std::shared_ptr<RopeAxes>& axes) {
        const std::lock_guard lock(device_.execution);
        device_.rope_axes = axes ? axes->view : View{};
    }

    // After token_inputs: BF16 image rows [count][width] take the place of the embeddings from cell `first` of the chunk on.
    void overlay_rows(DeviceRows& residual, uint32_t first, std::span<const uint16_t> rows, uint32_t streams) {
        const std::lock_guard lock(device_.execution);
        const uint64_t width = embedding_width_, count = width ? rows.size() / width : 0, row_bytes = width * sizeof(float);
        if (!count || rows.size() % width || residual.owner != &device_ || !streams ||
            residual.buffer->capacity < (first + count) * streams * row_bytes)
            throw std::invalid_argument("invalid image rows");
        const auto staging = scratch_buffer(device_, count * row_bytes, true);
        auto* values = static_cast<uint32_t*>(staging->mapped);
        for (size_t i = 0; i < rows.size(); ++i) values[i] = uint32_t(rows[i]) << 16;
        std::vector<Region> copies;
        copies.reserve(count * streams);
        for (uint64_t row = 0; row < count; ++row)
            for (uint32_t s = 0; s < streams; ++s)
                copies.push_back({row * row_bytes, ((first + row) * streams + s) * row_bytes, row_bytes});
        device_.begin();
        device_.order();
        device_.commands->copy(residual.buffer->handle, staging->handle, copies.data(), uint32_t(copies.size()));
        device_.order();
        device_.end_region();
    }

    void record_token_decode(const ScratchPool::Lease& embedding_rows,
                             const ScratchPool::Lease& embedding_gains, const ScratchPool::Lease& engram_rows,
                             const ScratchPool::Lease& engram_gains, DeviceRows& residual, DeviceRows& ngrams,
                             uint32_t count, uint32_t streams) {
        const uint64_t slots = tables_->slots();
        const auto embedding_stride = tables_->embedding().stride, engram_stride = tables_->engram_stride();
        if (native_list_) {
            if (count != uint32_t(native_list_->list.rows())) native_list_->list.hole("token rows of another width");
            else native_list_->list.entry({{address_of(embedding_rows->handle), reinterpret_cast<const uint32_t*>(address_of(embedding_gains->handle)), uint32_t(embedding_stride)},
                                           {address_of(engram_rows->handle), reinterpret_cast<const uint32_t*>(address_of(engram_gains->handle)), uint32_t(engram_stride)},
                                           streams, uint32_t(embedding_width_), uint32_t(slots), uint32_t(engram_width_), rows_of(residual), rows_of(ngrams)});
        }
        if (!token_dispatch_) {
            auto dispatch = std::make_unique<KernelSet>(device_);
            dispatch->operand_slots(2);
            dispatch->prepare = dispatch->build("sq4_rows_decode", "sq4_rows_decode");
            token_dispatch_ = std::move(dispatch);
        }
        struct Geometry { uint32_t width, row_bytes, rows, copies; };
        const auto bind_rows = [&](size_t set, const ScratchPool::Lease& packed, uint64_t packed_bytes,
                                   const ScratchPool::Lease& gains, uint64_t gain_bytes, DeviceRows& out,
                                   uint64_t out_bytes) {
            const View o{out.buffer->handle, 0, out_bytes};
            token_dispatch_->bind({View{packed->handle, 0, packed_bytes}, {gains->handle, 0, gain_bytes},
                                   o, o, o, o, o, o, o}, set);
        };
        bind_rows(0, embedding_rows, aligned(count * embedding_stride, 4), embedding_gains, count * 4, residual,
                  count * streams * embedding_width_ * sizeof(float));
        bind_rows(1, engram_rows, aligned(count * slots * engram_stride, 4), engram_gains, count * slots * 4, ngrams,
                  count * slots * engram_width_ * sizeof(float));
        device_.begin();
        const Geometry embed{embedding_width_, uint32_t(embedding_stride), count, streams};
        const Geometry engram{engram_width_, uint32_t(engram_stride), uint32_t(count * slots), 1};
        token_dispatch_->record(device_.commands, 0, token_dispatch_->prepare, embed,
                                (count * embedding_width_ / 4 + 127) / 128, 1);
        token_dispatch_->record(device_.commands, 1, token_dispatch_->prepare, engram,
                                (count * slots * engram_width_ / 4 + 127) / 128, 1);
        device_.end_region();
    }

    // One token per sequence: every row has its own n-gram history. Returns the new histories.
    std::vector<std::vector<int64_t>> token_inputs_rows(
        const std::vector<int64_t>& tokens,
        const std::vector<std::vector<int64_t>>& histories, DeviceRows& residual, DeviceRows& ngrams,
        uint32_t streams) {
        if (histories.size() != tokens.size()) throw std::invalid_argument("one n-gram history per token is required");
        const std::lock_guard lock(device_.execution);
        if (!tables_ || !tables_->configured()) throw std::runtime_error("token inputs are not configured");
        const uint64_t count = tokens.size(), slots = tables_->slots();
        if (!count || residual.owner != &device_ || ngrams.owner != &device_ || !streams ||
            residual.buffer->capacity < count * streams * embedding_width_ * sizeof(float) ||
            ngrams.buffer->capacity < count * slots * engram_width_ * sizeof(float))
            throw std::invalid_argument("invalid token input operands");
        const auto embedding_stride = tables_->embedding().stride, engram_stride = tables_->engram_stride();
        const auto embedding_rows = scratch_buffer(device_, aligned(count * embedding_stride, 4), true);
        const auto embedding_gains = scratch_buffer(device_, count * 4, true);
        const auto engram_rows = scratch_buffer(device_, aligned(count * slots * engram_stride, 4), true);
        const auto engram_gains = scratch_buffer(device_, count * slots * 4, true);
        std::vector<std::vector<int64_t>> next;
        // The first rows of a draft tree are the likeliest guesses, which `prefetch_token_rows` read while the drafter was at work.
        uint64_t ready = 0;
        if (row_prefetch_.armed) {
            row_prefetch_worker_.wait();
            row_prefetch_.armed = false;
            const auto& read = row_prefetch_;
            auto text = read.history;
            const auto follows = [&](const std::vector<int64_t>& history) {
                return history.size() >= read.history.size() && history.size() <= text.size() && std::equal(history.begin(), history.end(), text.end() - ptrdiff_t(history.size()));
            };
            while (!read.error && ready < std::min<uint64_t>(count, read.tokens.size()) && tokens[ready] == read.tokens[ready] && follows(histories[ready]))
                text.push_back(tokens[ready++]);
            std::memcpy(embedding_rows->mapped, read.embedding_rows.data(), ready * embedding_stride);
            std::memcpy(embedding_gains->mapped, read.embedding_gains.data(), ready * 4);
            std::memcpy(engram_rows->mapped, read.engram_rows.data(), ready * slots * engram_stride);
            std::memcpy(engram_gains->mapped, read.engram_gains.data(), ready * slots * 4);
        }
        for (uint64_t i = 0; i < count; ++i) {
            const int64_t one[1] = {tokens[i]};
            if (i < ready) {
                next.push_back(tables_->history_after(one, histories[i]));
                continue;
            }
            next.push_back(tables_->gather(one, histories[i],
                static_cast<uint8_t*>(embedding_rows->mapped) + i * embedding_stride,
                static_cast<uint32_t*>(embedding_gains->mapped) + i,
                static_cast<uint8_t*>(engram_rows->mapped) + i * slots * engram_stride,
                static_cast<uint32_t*>(engram_gains->mapped) + i * slots, false,
                count == 1 && gpu_expert_misses_ && expert_cache_quota_ &&
                    !consistent_decode_));
        }
        record_token_decode(embedding_rows, embedding_gains, engram_rows, engram_gains, residual, ngrams,
                            uint32_t(count), streams);
        return next;
    }

    // The first index of the largest value of each row of `rows` logits already on the device.
#include "step_ahead.inc"

    std::vector<uint32_t> argmax_rows(const DeviceRows& logits, uint32_t rows,
                                      uint32_t vocab) {
        const std::lock_guard lock(device_.execution);
        const auto result = record_argmax(logits, rows, vocab);
        if (native_list_) native_list_->list.argmax(reinterpret_cast<uint32_t*>(address_of(result->handle)));
        // Spin on the result instead of sleeping until its end; the words are host-coherent.
        if (rows <= 32) {
            auto* words = static_cast<volatile uint32_t*>(result->mapped);
            for (uint32_t i = 0; i < rows; ++i) words[i] = 0xffffffffu;
            device_.poll_words = words;
            device_.poll_count = rows;
        }
        device_.submit();
        const auto* ids = static_cast<const uint32_t*>(result->mapped);
        return {ids, ids + rows};
    }

    // `argmax_rows` with each winner's share of its row's softmax: the confidence of a draft head that scores every token.
    std::vector<std::pair<uint32_t, float>> argmax_shares(const DeviceRows& logits, uint32_t rows, uint32_t vocab) {
        const std::lock_guard lock(device_.execution);
        if (native_list_) native_list_->list.hole("a draft head's confidence");
        ScratchPool::Lease shares;
        const auto result = record_argmax(logits, rows, vocab, nullptr, &shares);
        device_.submit();
        std::vector<std::pair<uint32_t, float>> found(rows);
        for (uint32_t i = 0; i < rows; ++i) found[i] = {static_cast<const uint32_t*>(result->mapped)[i], static_cast<const float*>(shares->mapped)[i]};
        return found;
    }

    // Fold the previous layer's pending update into the residual streams on the device.
    void apply_pending(DeviceRows& residual, const DeviceRows& pending,
                       const DeviceRows& gates, uint32_t streams, uint32_t width, uint32_t tokens) {
        const std::lock_guard lock(device_.execution);
        const uint64_t residual_bytes = uint64_t(tokens) * streams * width * sizeof(float);
        const uint64_t pending_bytes = uint64_t(tokens) * width * sizeof(float);
        const uint64_t gate_bytes = uint64_t(tokens) * streams * sizeof(float);
        if (!tokens || residual.owner != &device_ || pending.owner != &device_ || gates.owner != &device_ ||
            residual.buffer->capacity < residual_bytes || pending.buffer->capacity < pending_bytes ||
            gates.buffer->capacity < gate_bytes)
            throw std::invalid_argument("invalid pending-update operands");
        if (native_list_) {
            if (native_noting() && !pending.update_bf16 && tokens == uint32_t(native_list_->list.rows())) native_list_->update = {rows_of(pending), rows_of(gates)};
            else native_list_->list.hole("a pending update that is applied behind the layers (taps of the MTP drafter)");
        }
        auto& hc = hyperconnection_kernels();
        struct Geometry { uint32_t width, streams, rank, tokens, has_update; float epsilon; };
        const Geometry shape{width, streams, 0, tokens, 1, 1e-6f};
        const View r{residual.buffer->handle, 0, residual_bytes};
        hc.bind({r, {pending.buffer->handle, 0, pending_bytes}, {gates.buffer->handle, 0, gate_bytes}, r, r, r, r, r, r});
        device_.begin();
        compute_barrier();
        hc.record(device_.commands, 0, pending.update_bf16 ? hc.find("hc_apply_u16") : hc.probe, shape, streams, tokens);
        device_.end_region();
    }

    bool supports_bf16_residual(uint32_t tokens) const { return tokens >= 2048; }

    // A residual of `elements` channels stored as bf16 (2 bytes each).
    std::unique_ptr<DeviceRows> create_rows_bf16(size_t elements) {
        const std::lock_guard lock(device_.execution);
        if (!elements || elements % 8 || elements * 2 > max_operand)
            throw std::invalid_argument("invalid bf16 row buffer size");
        auto state = std::make_unique<DeviceRows>();
        state->owner = &device_;
        state->bf16 = true;
        state->buffer = storage_buffer(device_, elements * 2, false);
        return state;
    }

    // fp32 residual -> bf16 residual (to_bf16) or back; both hold the same channels.
    void convert_residual(DeviceRows& wide, DeviceRows& narrow, bool to_bf16) {
        const std::lock_guard lock(device_.execution);
        if (wide.owner != &device_ || narrow.owner != &device_ || wide.bf16 || !narrow.bf16 ||
            wide.buffer->capacity != narrow.buffer->capacity * 2 || (wide.buffer->capacity / sizeof(float)) % 8)
            throw std::invalid_argument("invalid residual conversion operands");
        if (!convert_dispatch_) {
            auto dispatch = std::make_unique<KernelSet>(device_);
            dispatch->operand_slots(1);
            dispatch->prepare = dispatch->build("residual_convert", "residual_convert");
            convert_dispatch_ = std::move(dispatch);
        }
        const View w{wide.buffer->handle, 0, wide.buffer->capacity};
        const View n{narrow.buffer->handle, 0, narrow.buffer->capacity};
        convert_dispatch_->bind({w, n, w, w, w, w, w, w, w});
        struct Args { uint32_t groups, mode; };
        const Args args{uint32_t(wide.buffer->capacity / sizeof(float) / 8), (wide.buffer->capacity % (256*sizeof(float)) == 0 ? 2u : 0u) + (to_bf16 ? 0u : 1u)};
        device_.begin();
        compute_barrier();
        convert_dispatch_->record(device_.commands, 0, convert_dispatch_->prepare, args, (args.groups + 255) / 256, 1);
        compute_barrier();
        device_.end_region();
    }

    // Device rows a native prefill writes directly: (address, bytes; for a part of a buffer also its offset and size).
    MemoryRange export_rows(const DeviceRows& rows) {
        const std::lock_guard lock(device_.execution);
        if (rows.owner != &device_) throw std::invalid_argument("foreign device rows");
        return memory_of(*rows.buffer);
    }

    // Feature rows: copies the HyperConnection read of a requested layer (`hidden`, fp32 [tokens][2048]) into the bf16 ring
    // [layers][4096][2048] at slot position & 4095; of a chunk wider than the ring the later rows stay. `positions` (at most 32 entries, one per row) names the position of each row;
    // without it row t sits at `base` + t.
    // The rows of the next single-sequence window as a draft tree (window_tree.h); 0: a line.
    void set_window_tree(uint32_t tree) {
        const std::lock_guard lock(device_.execution);
        if (tree && !(tree & 1u)) throw std::invalid_argument("invalid draft tree");
        device_.window_tree = tree;
    }
    // The windows of the next pass over several sequences, in their order; empty: lines.
    void set_group_trees(const std::vector<uint32_t>& trees) {
        const std::lock_guard lock(device_.execution);
        for (const auto tree : trees) if (tree && !(tree & 1u)) throw std::invalid_argument("invalid draft tree");
        device_.group_trees = trees;
    }
    // The first `count` rows of an accepted path (four bits a row) of the window that begins at position `start` become the text: what they left in the attention
    // caches, the index rings and the drafter's `taps` layers of `ring` goes to their positions, and blocks of the index that hold them are made again.
    void keep_path(const std::vector<ProtectedAttentionState*>& attention, const std::vector<QsaIndexState*>& indexes, DeviceRows* ring, uint32_t taps,
                   uint32_t start, uint32_t path, uint32_t count) {
        namespace wt = shifter::window_tree;
        const std::lock_guard lock(device_.execution);
        constexpr uint64_t row = 2048 * 2, rows = 4096;
        if (!count || count > wt::kRows || wt::on_path(path, 0) || (taps && (!ring || ring->owner != &device_ || !ring->bf16 || ring->buffer->capacity < taps * rows * row)))
            throw std::invalid_argument("invalid path to keep");
        for (uint32_t d = 1; d < count; ++d)
            if (wt::on_path(path, d) <= wt::on_path(path, d - 1) || wt::on_path(path, d) >= wt::kRows) throw std::invalid_argument("invalid path to keep");
        uint32_t first = count;
        device_.begin();
        device_.order();
        // Neighbours go together where the two places do not overlap. A place may be read by one piece and written by the next: the pieces are in order.
        for (uint32_t d = 1, n; d < count; d += n) {
            const uint32_t from = wt::on_path(path, d);
            n = 1;
            if (from == d) continue;
            first = std::min(first, d);
            while (d + n < count && n < from - d && wt::on_path(path, d + n) == from + n) ++n;
            for (auto* state : attention) state->record_move(start + from, start + d, n);
            for (auto* index : indexes) index->record_move(start + from, start + d, n);
            for (uint32_t tap = 0; tap < taps; ++tap)
                for (uint32_t done = 0, m; done < n; done += m) {
                    const uint64_t a = (start + from + done) % rows, b = (start + d + done) % rows;
                    m = uint32_t(std::min({uint64_t(n - done), rows - a, rows - b}));
                    record_history_copy(device_, ring->buffer->handle, (tap * rows + a) * row, ring->buffer->handle, (tap * rows + b) * row, m * row);
                }
            device_.order();
        }
        if (first < count) {
            for (auto* index : indexes) index->record_blocks(start + first, start + count);
            device_.order();
        }
        device_.end_region();
    }
    void record_taps(const DeviceRows& hidden, DeviceRows& ring, uint32_t tap, uint32_t tokens,
                     uint32_t base, const std::vector<uint32_t>& positions) {
        const std::lock_guard lock(device_.execution);
        if (hidden.owner != &device_ || ring.owner != &device_ || hidden.bf16 || !ring.bf16 || !tokens ||
            hidden.buffer->capacity < uint64_t(tokens) * 2048 * sizeof(float) ||
            ring.buffer->capacity < uint64_t(tap + 1) * 4096 * 2048 * 2 || positions.size() > 32 ||
            (!positions.empty() && (positions.size() != tokens || verify_capture_)))
            throw std::invalid_argument("invalid tap recording operands");
        if (native_list_) {
            if (positions.empty() && !verify_capture_ && tokens == uint32_t(native_list_->list.rows()))
                native_list_->list.tap(rows_of(hidden), address_of(ring.buffer->handle), tap, base);
            else native_list_->list.hole("taps of several sequences");
        }
        if (!tap_dispatch_) {
            auto dispatch = std::make_unique<KernelSet>(device_);
            dispatch->operand_slots(1);
            dispatch->prepare = dispatch->build("tap_record", "tap_record");
            tap_dispatch_ = std::move(dispatch);
        }
        const View r{ring.buffer->handle, 0, ring.buffer->capacity};
        struct Args { uint32_t tokens, tap, flags, base, positions[8]; };
        device_.begin();
        compute_barrier();
        // the kernel takes 8 explicit positions: rows of several sequences go 8 at a time
        const uint32_t group = positions.empty() ? 4096u : 8u;
        for (uint32_t first = 0; first < tokens; first += group) {
            if (first && positions.empty()) compute_barrier();      // the same places of the ring again
            const uint32_t rows = std::min(group, tokens - first);
            const uint64_t skipped = uint64_t(first) * 2048 * sizeof(float);
            const View h{hidden.buffer->handle, skipped, hidden.buffer->capacity - skipped};
            const View table = verify_capture_
                ? View{verify_table_->handle, 0, uint64_t(tokens) * 16} : h;
            tap_dispatch_->bind({h, r, table, h, h, h, h, h, h});
            Args args{rows, tap, verify_capture_ ? 2u : positions.empty() ? 0u : 1u, verify_capture_ ? 0u : positions.empty() ? base + first : base, {}};
            for (size_t i = 0; i < rows && !positions.empty(); ++i) args.positions[i] = positions[first + i];
            tap_dispatch_->record(device_.commands, 0, tap_dispatch_->prepare, args, (rows * 256 + 255) / 256, 1);
        }
        compute_barrier();
        device_.end_region();
    }

    // ---- Block drafter (DFlash2) host: byte-range transfers and a generic replay of a recorded dispatch list ----

    // Overwrite a byte range of resident rows (any `rows` buffer) from the host; `values` is a float32 view of the bytes.
    // `deferred` copies the bytes at the start of the next d2_run, so the feature rows of a draft need no submission of their own.
    void write_bytes(DeviceRows& rows, uint64_t offset, std::span<const float> values, bool deferred = false) {
        const std::lock_guard lock(device_.execution);
        if (rows.owner != &device_ || offset % 4 || offset + values.size_bytes() > rows.buffer->capacity)
            throw std::invalid_argument("invalid byte upload");
        if (values.empty()) return;
        auto upload = scratch_buffer(device_, values.size_bytes(), true);
        std::memcpy(upload->mapped, values.data(), values.size_bytes());
        if (deferred) {
            deferred_uploads_.push_back({&rows, offset, values.size_bytes(), std::move(upload)});
            return;
        }
        device_.begin();
        const Region region{0, offset, values.size_bytes()};
        device_.commands->copy(rows.buffer->handle, upload->handle, &region, 1);
        device_.order();
        device_.end_region();
    }

    // Read a byte range back (synchronous; the data comes back as float32 words).
    FloatOutput read_bytes(const DeviceRows& rows, uint64_t offset, uint64_t bytes) {
        const std::lock_guard lock(device_.execution);
        if (rows.owner != &device_ || offset % 4 || bytes % 4 || !bytes || offset + bytes > rows.buffer->capacity)
            throw std::invalid_argument("invalid byte readback");
        const auto download = scratch_buffer(device_, bytes, true);
        device_.copy(rows.buffer->handle, download->handle, offset, 0, bytes);
        const auto* values = static_cast<const float*>(download->mapped);
        return {values, values + bytes / sizeof(float)};
    }

    // Host-visible rows for small control blocks the host rewrites before every submission (never while the GPU reads them).
    std::unique_ptr<DeviceRows> create_host_rows(size_t bytes) {
        const std::lock_guard lock(device_.execution);
        if (!bytes || bytes % 4) throw std::invalid_argument("invalid host row size");
        auto state = std::make_unique<DeviceRows>();
        state->owner = &device_;
        state->buffer = storage_buffer(device_, bytes, true);
        std::memset(state->buffer->mapped, 0, bytes);
        return state;
    }

    // The window of the draft tree (native/host/draft_tree.h) that the card grew (d2_selector_tree) at `offset` bytes of host memory, as its rows' tokens and
    // parents: the first of its nodes that pay for themselves by `worth[n]`, the tokens a round with n guesses must earn; all of them without it.
    std::pair<std::vector<int>, std::vector<int>> grown_tree(const DeviceRows& rows, uint64_t offset, int pending, int most, int side_depth,
                                                             const std::vector<double>& worth) {
        namespace trees = shifter::draft_tree;
        if (rows.owner != &device_ || !rows.buffer->mapped || offset % 4 || rows.buffer->capacity < offset + uint64_t(trees::kGrownWords) * 4)
            throw std::invalid_argument("invalid draft tree");
        const auto nodes = trees::nodes_of(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(rows.buffer->mapped) + offset), most, side_depth);
        const auto window = trees::grown(pending, std::span(nodes).first(worth.empty() ? nodes.size() : size_t(trees::paid(nodes, worth))));
        return {window.tokens, window.parents};
    }

    FloatOutput read_host_rows(const DeviceRows& rows, uint64_t offset, uint64_t bytes) {
        const std::lock_guard lock(device_.execution);
        if (rows.owner != &device_ || !rows.buffer->mapped || offset % 4 || bytes % 4 || offset + bytes > rows.buffer->capacity)
            throw std::invalid_argument("invalid host row read");
        const auto* values = reinterpret_cast<const float*>(static_cast<const char*>(rows.buffer->mapped) + offset);
        return {values, values + bytes / sizeof(float)};
    }

    void write_host_rows(DeviceRows& rows, uint64_t offset, std::span<const float> values) {
        const std::lock_guard lock(device_.execution);
        if (rows.owner != &device_ || !rows.buffer->mapped || offset % 4 || offset + values.size_bytes() > rows.buffer->capacity)
            throw std::invalid_argument("invalid host row write");
        std::memcpy(static_cast<char*>(rows.buffer->mapped) + offset, values.data(), values.size_bytes());
    }

    // Whether the drafter's matrices run from BF16 weights and from the SQ4 file's own codes: SYCL kernels for the matrix units.
    bool d2_native_forms() const {
        return shifter_sycl::kernel_known("xe2_d2_gemv_dyn");
    }

    // One drafter kernel (`name`, else `entry`); returns its index for d2_run.
    uint32_t d2_kernel(const std::string& name, const std::string& entry) {
        const std::lock_guard lock(device_.execution);
        if (!d2_dispatch_) {
            auto dispatch = std::make_unique<KernelSet>(device_);
            dispatch->operand_slots(kD2Sets);
            d2_dispatch_ = std::move(dispatch);
        }
        const bool matrix_layout = name.starts_with("d2_gemv_") || name == "d2_attn_chunks";
        const bool xe2_matrix = (name.starts_with("d2_gemv_") || (fast_verifier_ && name == "d2_attn_chunks")) && shifter_sycl::kernel_known(("xe2_" + name));
        auto kernel = name;
        if (xe2_matrix) {
            kernel = "xe2_" + name;
        } else if (matrix_layout) {
            if (name.starts_with("d2_gemv_"))
                kernel = "matrix_m" + std::to_string(8) + "_" + name;
            else
                kernel = "portable_" + name;
        }
        if (name.starts_with("vision_")) {
            d2_kernels_.push_back(d2_dispatch_->build_alias(name, "prepareQsaRows"));
            return uint32_t(d2_kernels_.size() - 1);
        }
        if (name.starts_with("d2_gemv_") && (name.ends_with("_bf16") || name.ends_with("_sq4"))) {   // SYCL kernels without a kernel, for the matrix units only
            if (!d2_native_forms()) throw std::invalid_argument("this device has no kernels for BF16 or SQ4 drafter weights");
            d2_kernels_.push_back(d2_dispatch_->build_alias("xe2_" + name, entry.c_str()));
            return uint32_t(d2_kernels_.size() - 1);
        }
        const auto chosen = d2_dispatch_->build(kernel, entry.c_str());
        d2_dispatch_->extra[name] = chosen;
        d2_kernels_.push_back(chosen);
        return uint32_t(d2_kernels_.size() - 1);
    }

    // Replay a dispatch list over eight storage buffers (bindings 0..7 of every kernel). `steps` holds rows of 21 words:
    // kernel index, grid x, y, z, barrier-after flag, 16 constant words. `set` picks one of four operand slots.
    // Several sequences: `buffers` holds k sets of eight (k >= 1), bound to operand slots set..set+k-1; a step's barrier
    // word carries its set (0..k-1) in bits 8 and up, so the sequences' kernels of one step share a barrier.
    static constexpr uint32_t kD2Sets = 4 + 64;
    void d2_run(const std::vector<DeviceRows*>& buffers, std::span<const float> steps, uint32_t set) {
        const std::lock_guard lock(device_.execution);
        const size_t sets = buffers.size() / 8;
        if (!d2_dispatch_ || buffers.empty() || buffers.size() % 8 || steps.size() % 21 || steps.empty() ||
            set + sets > kD2Sets)
            throw std::invalid_argument("invalid drafter replay");
        for (size_t k = 0; k < sets; ++k) {
            std::array<View, 9> views{};
            for (size_t i = 0; i < 8; ++i) {
                const auto* rows = buffers[k * 8 + i];
                if (!rows || rows->owner != &device_) throw std::invalid_argument("invalid drafter buffer");
                views[i] = {rows->buffer->handle, 0, rows->buffer->capacity};
            }
            views[8] = views[7];
            d2_dispatch_->bind(views, set + k);
        }
        const auto* words = reinterpret_cast<const uint32_t*>(steps.data());
        const auto count = steps.size() / 21;
        for (size_t i = 0; i < count; ++i)
            if (words[i * 21] >= d2_kernels_.size() || (words[i * 21 + 4] >> 8) >= sets)
                throw std::invalid_argument("unknown drafter kernel or set");
        const auto full = [&] {
            device_.order();
        };
        device_.begin();
        if (!deferred_uploads_.empty()) {
            for (const auto& upload : deferred_uploads_) {
                const Region region{0, upload.offset, upload.bytes};
                device_.commands->copy(upload.rows->buffer->handle, upload.staging->handle, &region, 1);
            }
            device_.order();
        }
        full();
        struct Push { uint32_t w[16]; } push;
        for (size_t i = 0; i < count; ++i) {
            const auto* row = words + i * 21;
            std::memcpy(push.w, row + 5, sizeof(push.w));
            d2_dispatch_->record(device_.commands, set + (row[4] >> 8), d2_kernels_[row[0]], push, row[1], row[2], row[3]);
            if (row[4] & 0xff) full();
        }
        // the last barrier also makes the results (Control is host-visible) available to the host
        device_.order();
        device_.end_region();
        deferred_uploads_.clear();
    }

    // ---- The shared draft head (recipes/draft_head.py; kernels/draft_head.cpp) ----

    static constexpr uint32_t kHeadChunk = 512, kHeadContext = 1024, kHeadKeep = 32, kHeadSlots = 512, kHeadUnused = 0xffffffffu, kHeadRows = 32, kHeadPasses = 16, kHeadPassBytes = 256;

    // The 2-bit proxy of the base vocabulary and of each seat's context rows, over the packed output head that it was made from.
    struct DraftHeadState {
        PackedOperand head;
        uint32_t base{}, seats{}, stride{};
        std::unique_ptr<Buffer> source;         // host: the context tables, then the passes (seats and penalties)
        std::unique_ptr<Buffer> map, proxy, gains;                      // of the base rows, then of each seat's context rows
        std::unique_ptr<Buffer> rotated, codes, about, parts;
        std::unique_ptr<Buffer> picked;         // host: two words for each hidden row of each pass (draft_refine)
        std::vector<uint32_t> shown;            // the context tables as the card has them
        uint64_t bytes() const {
            uint64_t all = 0;
            for (const auto* each : {&map, &proxy, &gains, &rotated, &codes, &about, &parts}) all += (*each)->allocated;
            return all;
        }
    };

    std::unique_ptr<DraftHeadState> create_draft_head(size_t weights, size_t scales, int64_t signs, uint32_t columns, uint32_t rows, uint32_t bits,
                                                      const std::vector<uint32_t>& ids, uint32_t seats) {
        const std::lock_guard lock(device_.execution);
        const PackedOperand head{weights, scales, signs, columns, 0, rows, bits, -1, -1};
        if (columns != 2048 || signs < 0 || (bits != 4 && bits != 5 && bits != 6 && bits != 8))
            throw std::invalid_argument("the draft head reads output heads of 2,048 rotated columns with 4, 5, 6 or 8 bits");
        if (ids.empty() || ids.size() % (2 * kHeadChunk) || ids.size() / kHeadChunk + kHeadContext / kHeadChunk > kHeadSlots || !seats || seats > 16 || *std::max_element(ids.begin(), ids.end()) >= rows)
            throw std::invalid_argument("invalid base vocabulary of the draft head");
        if (!head_dispatch_) {
            auto dispatch = std::make_unique<KernelSet>(device_);
            dispatch->operand_slots(1);
            head_proxy_ = dispatch->build_alias("draft_proxy", "draft_head");
            head_rotate_ = dispatch->build_alias("draft_rotate", "draft_head");
            head_screen_ = dispatch->build_alias("draft_screen", "draft_head");
            head_refine_ = dispatch->build_alias("draft_refine", "draft_head");
            head_dispatch_ = std::move(dispatch);
        }
        auto state = std::make_unique<DraftHeadState>();
        state->head = head;
        state->base = uint32_t(ids.size());
        state->seats = seats;
        state->stride = parameters(head, 1).row_stride;
        const auto make = [&](uint64_t bytes) { return storage_buffer(device_, bytes, false); };
        const uint64_t context = uint64_t(seats) * kHeadContext;
        state->source = storage_buffer(device_, context * 4 + kHeadPasses * kHeadPassBytes, true);
        state->map = make((state->base + context) * 4);
        state->proxy = make((state->base + context) * columns / 4);
        state->gains = make((state->base + context) * 4);
        state->rotated = make(uint64_t(kHeadRows) * columns * 4);
        state->codes = make(uint64_t(kHeadRows) * columns);
        state->about = make(uint64_t(kHeadRows) * 8);
        state->parts = make(uint64_t(kHeadRows) * ((state->base + kHeadContext) / kHeadChunk) * (kHeadKeep * 8 + 8));
        state->picked = storage_buffer(device_, kHeadPasses * kHeadPassBytes, true);
        std::memset(state->picked->mapped, 0, kHeadPasses * kHeadPassBytes);
        std::memset(state->source->mapped, 0, kHeadPasses * kHeadPassBytes + context * 4);
        auto* tables = static_cast<uint32_t*>(state->source->mapped);
        std::fill_n(tables, context, kHeadUnused);
        state->shown.assign(context, kHeadUnused);
        const auto listed = scratch_buffer(device_, ids.size() * 4, true);
        std::memcpy(listed->mapped, ids.data(), ids.size() * 4);
        device_.begin();
        for (uint32_t first = 0; first < state->base; first += 32768)
            pack_head_rows(*state, {listed->handle, 0, ids.size() * 4}, false, first, first, std::min(state->base - first, 32768u));
        pack_head_rows(*state, {state->source->handle, 0, context * 4}, true, 0, 0, uint32_t(context));
        compute_barrier();
        device_.submit();
        return state;
    }

    // Recorded: candidates `first` on, of the base or of the context rows, take the head rows that `source` names from `from` on.
    void pack_head_rows(DraftHeadState& state, View source, bool context, uint32_t first, uint32_t from, uint32_t count) {
        struct Push { uint32_t bits, stride, scale_stride, first, from; } push{state.head.bits, state.stride, 2, (context ? state.base : 0) + first, from};
        const auto whole = [](const std::unique_ptr<Buffer>& buffer) { return View{buffer->handle, 0, buffer->capacity}; };
        const auto weights = view(state.head.weights, uint64_t(state.head.rows) * state.stride);
        head_dispatch_->bind({weights, view(state.head.scales, uint64_t(state.head.rows) * 2), source, whole(state.proxy), whole(state.gains), whole(state.map),
                              weights, weights, weights});
        head_dispatch_->record(device_.commands, 0, head_proxy_, push, count, 1);
    }

    // The context table of a seat, unused places 0xffffffff. Records the rows that changed; no pass that reads this seat may be running.
    uint32_t draft_head_context(DraftHeadState& state, uint32_t seat, std::span<const float> values) {
        const std::lock_guard lock(device_.execution);
        if (seat >= state.seats || values.size() != kHeadContext) throw std::invalid_argument("invalid context table of the draft head");
        const auto* table = reinterpret_cast<const uint32_t*>(values.data());
        const size_t at = size_t(seat) * kHeadContext;
        for (uint32_t i = 0; i < kHeadContext; ++i)
            if (table[i] != kHeadUnused && table[i] >= state.head.rows) throw std::invalid_argument("a context token lies outside the output head");
        std::vector<std::pair<uint32_t, uint32_t>> runs;       // (first, count) of changed places, joined over short gaps
        for (uint32_t i = 0; i < kHeadContext; ++i) {
            if (table[i] == state.shown[at + i]) continue;
            if (!runs.empty() && i - (runs.back().first + runs.back().second) < 64) runs.back().second = i + 1 - runs.back().first;
            else runs.push_back({i, 1});
        }
        if (runs.empty()) return 0;
        std::memcpy(static_cast<uint32_t*>(state.source->mapped) + at, table, kHeadContext * 4);
        std::copy_n(table, kHeadContext, state.shown.begin() + at);
        device_.begin();
        compute_barrier();
        uint32_t packed = 0;
        for (const auto& [first, count] : runs) {
            pack_head_rows(state, {state.source->handle, 0, uint64_t(state.seats) * kHeadContext * 4}, true, uint32_t(at) + first, uint32_t(at) + first, count);
            packed += count;
        }
        compute_barrier();
        device_.end_region();
        return packed;
    }

    // What pass `pass` of the next submission reads: the seat of each sequence and its (presence, frequency) and pending token.
    void draft_head_pass(DraftHeadState& state, uint32_t pass, const std::vector<uint32_t>& seats, const std::vector<float>& penalties,
                         const std::vector<uint32_t>& pending) {
        const std::lock_guard lock(device_.execution);
        if (pass >= kHeadPasses || seats.empty() || seats.size() > 16 || (!penalties.empty() && penalties.size() != 2 * seats.size()) || (!pending.empty() && pending.size() != seats.size()) ||
            *std::max_element(seats.begin(), seats.end()) >= state.seats)
            throw std::invalid_argument("invalid pass of the draft head");
        auto* words = static_cast<uint32_t*>(state.source->mapped) + size_t(state.seats) * kHeadContext + pass * kHeadPassBytes / 4;
        std::copy(seats.begin(), seats.end(), words);
        std::memset(words + 16, 0, 32 * 4);
        if (!penalties.empty()) std::memcpy(words + 16, penalties.data(), penalties.size() * 4);
        std::copy(pending.begin(), pending.end(), words + 48);
    }

    // Records pass `pass`: `each` hidden rows of each of `sequences` sequences, the
    // best `keep` candidates of a sequence go to its own `outs` buffer at `out_offset`: `span` rows of scores, then `span` rows of tokens. One buffer for
    // several sequences takes the rows of all of them; without buffers only `picked` has the result. `counts`: buffers with how often each token
    // was shown, at `counts_offset`, for scores less the penalties.
    void draft_head_run(DraftHeadState& state, uint32_t pass, const DeviceRows& hidden, uint32_t sequences, uint32_t each, uint32_t keep,
                        const std::vector<DeviceRows*>& outs, uint64_t out_offset, uint32_t span, const std::vector<DeviceRows*>& counts,
                        uint64_t counts_offset) {
        const std::lock_guard lock(device_.execution);
        const uint32_t tokens = sequences * each, chunks = state.base / kHeadChunk, lines = outs.size() > 1 ? each : tokens;
        const uint32_t own = kHeadContext / kHeadChunk, slots = chunks + own;
        const uint64_t hidden_bytes = uint64_t(tokens) * state.head.columns * 4, out_bytes = uint64_t(span) * keep * 8;
        if (pass >= kHeadPasses || !sequences || sequences > 16 || !each || tokens > kHeadRows || keep > kHeadKeep ||
            hidden.owner != &device_ || hidden.buffer->capacity < hidden_bytes || (outs.size() > 1 && outs.size() != sequences) || (outs.empty() != !keep) ||
            (!outs.empty() && (lines > span || out_offset % 256)) || (!counts.empty() && (counts.size() != outs.size() || sequences != outs.size())))
            throw std::invalid_argument("invalid run of the draft head");
        for (const auto* each_out : outs)
            if (!each_out || each_out->owner != &device_ || each_out->buffer->capacity < out_offset + out_bytes) throw std::invalid_argument("invalid result rows of the draft head");
        for (const auto* shown : counts)
            if (!shown || shown->owner != &device_ || counts_offset % 256 || shown->buffer->capacity < counts_offset + uint64_t(state.head.rows) * 4)
                throw std::invalid_argument("invalid token counts of the draft head");
        const auto whole = [](const std::unique_ptr<Buffer>& buffer) { return View{buffer->handle, 0, buffer->capacity}; };
        const auto rotated = whole(state.rotated), parts = whole(state.parts);
        const View facts{state.source->handle, uint64_t(state.seats) * kHeadContext * 4 + uint64_t(pass) * kHeadPassBytes, kHeadPassBytes};
        const View picked{state.picked->handle, uint64_t(pass) * kHeadPassBytes, kHeadPassBytes};
        const auto shown = [&](size_t k) { return counts.empty() ? facts : View{counts[k]->buffer->handle, counts_offset, uint64_t(state.head.rows) * 4}; };
        device_.begin();
        compute_barrier();
        head_dispatch_->bind({view(size_t(state.head.signs), state.head.columns), {hidden.buffer->handle, 0, hidden_bytes}, rotated, whole(state.codes), whole(state.about),
                              rotated, rotated, rotated, rotated});
        const std::array<uint32_t, 1> none{};
        head_dispatch_->record(device_.commands, 0, head_rotate_, none, tokens, 1);
        compute_barrier();
        for (uint32_t k = 0; k < (counts.empty() ? 1 : sequences); ++k) {           // penalties differ between sequences
            const std::array<uint32_t, 6> screen{chunks, tokens, each, slots, k, !counts.empty()};
            head_dispatch_->bind({whole(state.proxy), whole(state.gains), whole(state.map), whole(state.codes), whole(state.about), parts, facts, shown(k), facts});
            head_dispatch_->record(device_.commands, 0, head_screen_, screen, chunks + own * (counts.empty() ? sequences : 1), 1);
        }
        compute_barrier();
        struct Push { uint32_t bits, stride, scale_stride, slots, first, out, span, sequence, counted; };
        const auto weights = view(state.head.weights, uint64_t(state.head.rows) * state.stride);
        for (size_t k = 0; k < std::max<size_t>(outs.size(), 1); ++k) {
            const Push push{state.head.bits, state.stride, 2, slots, uint32_t(k) * each, keep, span, uint32_t(k), !counts.empty()};
            head_dispatch_->bind({weights, view(state.head.scales, uint64_t(state.head.rows) * 2), outs.empty() ? picked : View{outs[k]->buffer->handle, out_offset, out_bytes},
                                  rotated, parts, picked, shown(k), facts, facts});
            head_dispatch_->record(device_.commands, 0, head_refine_, push, lines, 1);
        }
        compute_barrier();
        device_.end_region();
    }

    // Pass 0 over one hidden row of each sequence; submits, and waits for the best token of each row and its share.
    std::vector<std::pair<uint32_t, float>> draft_head_best(DraftHeadState& state, const DeviceRows& hidden, uint32_t sequences) {
        if (!sequences || sequences > 16) throw std::invalid_argument("invalid run of the draft head");
        auto* words = static_cast<volatile uint32_t*>(state.picked->mapped);
        for (uint32_t i = 0; i < 2 * sequences; ++i) words[i] = kHeadUnused;        // neither a token nor a share
        draft_head_run(state, 0, hidden, sequences, 1, 0, {}, 0, 0, {}, 0);
        const std::lock_guard lock(device_.execution);
        device_.poll_words = words;
        device_.poll_count = 2 * sequences;
        device_.submit();
        std::vector<std::pair<uint32_t, float>> best;
        for (uint32_t row = 0; row < sequences; ++row) best.push_back({words[2 * row], std::bit_cast<float>(uint32_t(words[2 * row + 1]))});
        return best;
    }

    // ---- the screened output head (kernels/screened_head.cpp)

    static constexpr uint32_t kScreenedRows = 8, kScreenedGroups = 128;
    // The copy, the activations as INT8 with their facts, the largest score of every 16 rows, and the list behind its length.
    static uint64_t screened_head_bytes(uint32_t rows) {
        return uint64_t(rows) * (256 + 32) + kScreenedRows * (2048 + 68) + uint64_t(rows) / 16 * kScreenedRows * 4 + (16 + uint64_t(rows)) * 4 + 4 * 256;
    }
    static bool screens_head(uint32_t columns, uint32_t rows, uint32_t bits, bool rotated) {
        return columns == 2048 && rotated && (bits == 6 || bits == 8) && rows % 256 == 0 && rows <= 262144;
    }
    // Fits the copy from the packed rows of the output head. Throws where no kernel takes this head.
    void fit_screened_head(size_t weights, size_t scales, int64_t signs, uint32_t columns, uint32_t rows, uint32_t bits, float margin) {
        const std::lock_guard lock(device_.execution);
        if (!screens_head(columns, rows, bits, signs >= 0) || !rows || rows % 256 || rows > 262144)
            throw std::invalid_argument("the screened head reads SQ6 and SQ8 output heads of 2,048 rotated columns");
        auto screen = std::make_unique<ScreenedHead>();
        screen->head = {weights, scales, signs, columns, 0, rows, bits, -1, -1};
        screen->margin = margin;
        screen->kernels = std::make_unique<KernelSet>(device_);
        screen->kernels->operand_slots(1);
        for (const char* name : {"screened_fit", "screened_input", "screened_scores", "screened_list", bits == 6 ? "screened_exact_b6" : "screened_exact_b8"})
            screen->kernels->build_alias(name, name);
        screen->copy = storage_buffer(device_, uint64_t(rows) * (256 + 32), false);
        screen->codes = storage_buffer(device_, kScreenedRows * 2048, false);
        screen->facts = storage_buffer(device_, kScreenedRows * 68, false);
        screen->tops = storage_buffer(device_, uint64_t(rows) / 16 * kScreenedRows * 4, false);
        screen->list = storage_buffer(device_, (16 + uint64_t(rows)) * 4, false);
        const auto params = parameters(screen->head, 1);
        const auto packed = view(weights, uint64_t(rows) * params.row_stride), gains = view(scales, uint64_t(rows) * 2), copy = whole(screen->copy);
        device_.begin();
        screen->kernels->bind({packed, gains, copy, packed, packed, packed, packed, packed, packed});
        for (uint32_t first = 0; first < rows; first += 32768) {
            const std::array<uint32_t, 6> push{bits, params.row_stride, 2, first, rows, 0};
            screen->kernels->record(device_.commands, 0, screen->kernels->find("screened_fit"), push, std::min(rows - first, 32768u), 1);
        }
        compute_barrier();
        device_.submit();
        device_bytes_ += screened_head_bytes(rows);     // the copy and its scratch count as weights, as on the other backends
        screened_head_ = std::move(screen);
    }
    // Recorded: approximate scores of the whole vocabulary for up to eight hidden rows, with the exact ones of every row within the margin.
    void project_screened(const DeviceRows& input, const DeviceRows& output) {
        const std::lock_guard lock(device_.execution);
        const shifter_native::KernelRegion scope(region_, "output head");
        if (!screened_head_) throw std::logic_error("no screened head was fitted");
        auto& s = *screened_head_;
        const uint32_t tokens = input_tokens({}, &input, s.head.columns);
        const uint64_t input_bytes = uint64_t(tokens) * s.head.columns * 4, score_bytes = uint64_t(tokens) * s.head.rows * 4;
        if (tokens > kScreenedRows || output.owner != &device_ || output.buffer->capacity < score_bytes) throw std::invalid_argument("invalid rows of the screened head");
        if (native_list_) native_list_->list.hole("the screened output head");
        auto params = parameters(s.head, tokens);
        const auto rotated = scratch_buffer(device_, input_bytes);
        const View basis{rotated->handle, 0, input_bytes}, scores{output.buffer->handle, 0, score_bytes};
        auto& dispatch = packed_kernels();
        dispatch.bind(projection_views(s.head, params, {input.buffer->handle, 0, input_bytes}, basis, scores));
        device_.begin();
        compute_barrier();
        record_rotation(dispatch, 0, params, false, false);
        compute_barrier();
        runs_.ran(region_, "screened", nullptr, s.head.bits);
        const auto codes = whole(s.codes), facts = whole(s.facts), tops = whole(s.tops), list = whole(s.list);
        struct Push { uint32_t rows, tokens; float margin; } const push{s.head.rows, tokens, s.margin};
        const auto run = [&](const char* name, const std::array<View, 9>& views, const auto& constants, uint32_t groups) {
            s.kernels->bind(views);
            s.kernels->record(device_.commands, 0, s.kernels->find(name), constants, groups, 1);
            compute_barrier();
        };
        run("screened_input", {basis, codes, facts, basis, basis, basis, basis, basis, basis}, push, tokens);
        run("screened_scores", {whole(s.copy), codes, facts, scores, tops, codes, codes, codes, codes}, push, s.head.rows / 256);
        run("screened_list", {scores, tops, list, tops, tops, tops, tops, tops, tops}, push, 1);
        const auto packed = view(s.head.weights, uint64_t(s.head.rows) * params.row_stride), gains = view(s.head.scales, uint64_t(s.head.rows) * 2);
        params.mapped_rows = 1;
        params.output_stride = s.head.rows;
        run(s.head.bits == 6 ? "screened_exact_b6" : "screened_exact_b8", {packed, gains, basis, basis, basis, scores, list, basis, list}, params, kScreenedGroups);
        device_.end_region();
    }
    // Qualification: the rows that the last run scored again, in order.
    std::vector<uint32_t> screened_rows() {
        const std::lock_guard lock(device_.execution);
        if (!screened_head_) throw std::logic_error("no screened head was fitted");
        auto& list = *screened_head_->list;
        const auto host = scratch_buffer(device_, list.capacity, true);
        const Region region{0, 0, list.capacity};
        device_.begin();
        device_.order();
        device_.commands->copy(host->handle, list.handle, &region, 1);
        device_.order();
        device_.submit();
        const auto* words = static_cast<const uint32_t*>(host->mapped);
        return {words + 16, words + 16 + std::min(words[0], screened_head_->head.rows)};
    }

    // Gpu::capture_begin with what is dead at the start of a pass: the idle scratch and the step's `rows`.
    void capture_begin(int count, const std::vector<DeviceRows*>& rows) {
        const std::lock_guard lock(device_.execution);
        device_.gpu->capture_begin(count);
        if (device_.scratch) device_.scratch->capture_idle(*device_.gpu);
        for (const auto* each : rows)
            if (each && each->owner == &device_ && each->buffer) device_.gpu->capture_temporary(each->buffer->handle, each->buffer->capacity);
    }

    void capture_layer(int layer) { device_.gpu->capture_layer(layer); }
    std::string capture_end(bool replay) { return device_.gpu->capture_end(replay); }
    std::string cut(long launches, int what) { return device_.gpu->cut(launches, what); }

    std::unique_ptr<DeviceRows> create_rows(size_t elements) {
        const std::lock_guard lock(device_.execution);
        return make_rows(elements);
    }

    // Rows allocated for the widest step serve a narrower one: the blocks take their token count from the size of their operand.
    void fit_rows(DeviceRows& rows, size_t elements) {
        const std::lock_guard lock(device_.execution);
        const uint64_t bytes = uint64_t(elements) * sizeof(float);
        if (rows.owner != &device_ || !elements || bytes > rows.buffer->allocated) throw std::invalid_argument("rows exceed their allocation");
        rows.buffer->capacity = bytes;
    }

    // Read selected rows (each `width` floats) of a device row buffer: the device copies only those rows.
    FloatOutput read_rows(const DeviceRows& state, const std::vector<uint32_t>& rows, uint32_t width) {
        const std::lock_guard lock(device_.execution);
        if (state.owner != &device_) throw std::invalid_argument("residual belongs to another device");
        const uint64_t row_bytes = uint64_t(width) * sizeof(float);
        if (rows.empty() || !width)
            throw std::invalid_argument("invalid row selection");
        std::vector<Region> regions;
        for (size_t i = 0; i < rows.size(); ++i) {
            if ((uint64_t(rows[i]) + 1) * row_bytes > state.buffer->capacity)
                throw std::invalid_argument("row selection is outside the buffer");
            regions.push_back({uint64_t(rows[i]) * row_bytes, uint64_t(i) * row_bytes, row_bytes});
        }
        const auto download = scratch_buffer(device_, rows.size() * row_bytes, true);
        device_.begin();
        device_.order();
        device_.commands->copy(download->handle, state.buffer->handle, regions.data(), uint32_t(regions.size()));
        device_.order();
        device_.submit();
        const auto* values = static_cast<const float*>(download->mapped);
        return {values, values + rows.size() * width};
    }

    // Overwrite resident rows from the host. In a batch the copy is queued with the
    // regions around it; the staging buffer is held until the batch completes.
    void write_rows(DeviceRows& rows, std::span<const float> values) {
        const std::lock_guard lock(device_.execution);
        if (rows.owner != &device_ || rows.buffer->capacity != values.size_bytes())
            throw std::invalid_argument("resident rows do not match the upload");
        const auto upload = scratch_buffer(device_, values.size_bytes(), true);
        std::memcpy(upload->mapped, values.data(), values.size_bytes());
        device_.begin();
        const Region region{0, 0, values.size_bytes()};
        device_.commands->copy(rows.buffer->handle, upload->handle, &region, 1);
        device_.order();
        device_.end_region();
    }

    std::array<FloatOutput, 3> hyperconnection(
        size_t gain_weights, uint32_t streams, float epsilon,
        const PackedOperand& down, const PackedOperand& up, const std::optional<PackedOperand>& injection,
        std::span<const float> residual,
        std::span<const float> pending, std::span<const float> previous_gates,
        DeviceRows* resident = nullptr,
        const DeviceRows* resident_pending = nullptr, const DeviceRows* resident_old_gates = nullptr,
        DeviceRows* resident_hidden = nullptr, DeviceRows* resident_gates = nullptr) {
        if (native_list_ && injection && resident && resident_hidden && resident_gates)
            native_note_mixer(gain_weights, epsilon, down, up, *injection, *resident, resident_pending, resident_old_gates,
                              *resident_hidden, *resident_gates);
        else if (native_list_ && !injection)
            native_note_head_mix(gain_weights, epsilon, down, up, resident, resident_pending, resident_old_gates, resident_hidden);
        const std::lock_guard lock(device_.execution);
        const shifter_native::KernelRegion scope(region_, "hyper-connections");
        if (resident && (resident->owner != &device_ || !residual.empty()))
            throw std::invalid_argument("invalid device residual");
        const bool bf16 = resident && resident->bf16;
        const auto bytes = resident ? resident->buffer->capacity : residual.size_bytes();
        const auto elements = bytes / (bf16 ? 2 : sizeof(float));
        if (!down.columns || !elements || elements % down.columns || elements / down.columns > UINT32_MAX)
            throw std::invalid_argument("input does not contain complete residual rows");
        const auto tokens = static_cast<uint32_t>(elements / down.columns);
        if (!streams || !(epsilon > 0) || !std::isfinite(epsilon) || down.columns % streams ||
            (injection && (injection->columns != down.columns || injection->rows != streams)) ||
            up.columns != down.rows || up.rows != down.columns || up.signs >= 0)
            throw std::invalid_argument("invalid hyperconnection dimensions");
        const auto width = down.columns / streams;
        const auto pointwise_limit = uint64_t(max_groups_x) * 128;
        const bool has_update = resident_pending || !pending.empty();
        if (bool(resident_pending) != bool(resident_old_gates) ||
            (resident_pending && (!pending.empty() || !previous_gates.empty())) ||
            (resident_gates && !injection))
            throw std::invalid_argument("invalid hyperconnection activation binding");
        if ((has_update && !resident_pending && (pending.size() != uint64_t(tokens) * width ||
                            previous_gates.size() != uint64_t(tokens) * streams)) ||
            (!has_update && !previous_gates.empty()) || uint64_t(tokens) * std::max(width, down.rows) > pointwise_limit)
            throw std::invalid_argument("invalid hyperconnection operands");
        if (resident && !bf16 && resident_hidden && resident_gates && injection && tokens <= decode_rows() && streams == 4 && width == 2048 &&
            hc_decode_eligible(hc_format(streams, down, up, injection)) &&
            (!has_update || (resident_pending && resident_old_gates))) {
            if (auto* fused = hc_fused_kernels())
                return hyperconnection_fused(*fused, gain_weights, epsilon, down, up, *injection, tokens, *resident,
                                              resident_pending, resident_old_gates, *resident_hidden, *resident_gates,
                                              has_update);
        }
        if (resident_pending && resident_pending->update_bf16)
            throw std::runtime_error("a bf16 pending update needs the prefill HyperConnection chain");
        {
            const auto rows = parameters(down, tokens), mixed = parameters(up, tokens);
            runs_.ran("hyper-connections", tokens <= 8 ? "separate kernels" :
                      (use_int8_gemm(rows) || use_f16_gemm(rows)) && (use_f16_gemm(mixed) || expands_hc_up(packed_kernels(), mixed))
                      ? "separate matrix kernels" : "general",
                      !hc_chain_eligible(streams, down, up, injection) ? "no fused kernel for this format or shape" :
                      !injection ? "the last mixer has no injection" : "this pass or device has no fused kernel", down.bits);
        }
        struct Geometry { uint32_t width, streams, rank, tokens, has_update; float epsilon; };
        const Geometry shape{width, streams, down.rows, tokens, uint32_t(has_update), epsilon};
        const auto rank_bytes = uint64_t(tokens) * down.rows * sizeof(float);
        const auto full_bytes = elements * sizeof(float);
        const auto out_bytes = full_bytes / streams;
        const auto gate_bytes = uint64_t(tokens) * streams * sizeof(float);
        const auto upload = resident ? ScratchPool::Lease{} : operand_buffer(bytes, true);
        const auto& source = resident ? *resident->buffer : *upload;
        const auto rotated_injection = injection && injection->signs >= 0 && injection->signs != down.signs
                                     ? operand_buffer(bytes) : ScratchPool::Lease{};
        const auto low = operand_buffer(rank_bytes);
        auto& packed = packed_kernels();
        const bool expands_up = expands_hc_up(packed, parameters(up, tokens));
        const auto m8_mix = tokens >= 128 && streams == 4 && width == 2048 && (up.bits == 8 || expands_up) &&
            up.columns == 256 && up.rows == 8192 && up.signs < 0
            ? packed.find("hc_up_mix_m8") : KernelRef{};
        auto d = parameters(down, tokens);
        const auto u = parameters(up, tokens);
        const auto j = injection ? parameters(*injection, tokens) : Projection{};
        const bool fused_down = d.uses_signs && protected_dense(d) && fuse_rotation(packed, d);
        d.code_layout = fused_down && dense_panels_sg16_ && use_int8_gemm(d) && panel_ready(d, false) ? 1u : 0u;
        const bool keep_rotation = injection && j.uses_signs && !rotated_injection;
        const auto prep = m8_mix && !expands_up && fused_down && !rotated_injection && d.columns == 8192
                        ? packed.find("hc_prepare_protected") : KernelRef{};
        const auto compact = prep && keep_rotation && j.rows == 4 && j.columns == 8192 &&
                             j.bits == 8 && j.row_stride == 8192 && j.scale_stride == 2 && j.mapped_rows <= 1
                           ? packed.find("hc_inject_compact") : KernelRef{};
        // Normalized values are already BF16. Pack them only when the mix
        // is their sole reader. A raw injection still needs FP32 addressing.
        const bool paired_normal = prep && (!injection || compact);
        if (bf16 && (!paired_normal || !prep || !resident_hidden))
            throw std::runtime_error("B70 compact residual requires protected M8 preparation");
        // 16-lane fp16 up projection: it rebuilds the normalized residual from the stripes and the four inverse RMS values
        // that the preparation stores, so no normalized copy is written. The activated low rank (fp16) and the inverse
        // values live at the start of the normalized buffer.
        const KernelRef f16_activate = m8_mix && prep && compact && bf16 && paired_normal ? packed.find("hc_activate_f16")
                                                                                          : KernelRef{};
        const KernelRef f16_mix = f16_activate ? packed.find("hc_up_mix_f16") : KernelRef{};
        const uint64_t inverse_bytes = uint64_t(tokens) * 4 * sizeof(float);
        const uint64_t acts_offset = aligned(inverse_bytes, 4096);
        const uint64_t acts_bytes = uint64_t((tokens + 127) / 128 * 128) * 256 * 2;
        const auto normal_bytes = paired_normal ? full_bytes / 2 : full_bytes;
        const auto normalized = operand_buffer(normal_bytes);
        const auto rotation_bytes = compact ? full_bytes / 2 : full_bytes;
        const auto rotated = down.signs >= 0 ? operand_buffer(rotation_bytes) : ScratchPool::Lease{};
        const auto mix = m8_mix ? ScratchPool::Lease{} : operand_buffer(bytes);
        const auto output = activation_output(resident_hidden, out_bytes);
        const auto gates = injection ? activation_output(resident_gates, gate_bytes) : ScratchView{};
        const auto previous = has_update ? activation_input(pending, resident_pending, out_bytes) : ScratchView{};
        const auto previous_gate = has_update ? activation_input(previous_gates, resident_old_gates, gate_bytes)
                                              : ScratchView{};
        if (upload) std::memcpy(upload->mapped, residual.data(), bytes);
        const View r{source.handle, 0, bytes}, normal{normalized->handle, 0, normal_bytes};
        const View rot{rotated ? rotated->handle : normalized->handle, 0, rotation_bytes};
        const View inject_rot{rotated_injection ? rotated_injection->handle : rot.base, 0, rotation_bytes};
        const View rank{low->handle, 0, rank_bytes}, logits{m8_mix ? normalized->handle : mix->handle, 0, normal_bytes};
        const auto value = output.view;
        auto& hc = hyperconnection_kernels();
        const auto gain = view(gain_weights, uint64_t(down.columns) * sizeof(float));
        hc.bind({r, has_update ? previous.view : r,
                 has_update ? previous_gate.view : r,
                 gain, normal, rank, logits, value, r});
        const auto views = projection_views(down, d, normal, rot, rank);
        packed.bind(views, 0);
        if (injection)
            packed.bind(projection_views(*injection, j, normal, inject_rot, gates.view), 1);
        if (f16_mix) {
            auto views = projection_views(up, u, normal, rank, value);
            views[2] = {normalized->handle, 0, inverse_bytes};
            views[3] = r;
            views[4] = {normalized->handle, acts_offset, acts_bytes};
            views[6] = gain;
            views[7] = rank;
            packed.bind(views, 2);
        } else {
            packed.bind(m8_mix ? projection_views(up, u, normal, rank, value) :
                                 projection_views(up, u, rank, rank, logits), 2);
        }
        device_.begin();
        if (resident || resident_pending || resident_hidden || resident_gates)
            device_.order();
        if (prep) {
            // Reuse the preparation push layout. This entry reads row_offset
            // as epsilon bits and mapped_rows as the pending-update flag.
            auto params = d;
            params.row_offset = std::bit_cast<uint32_t>(epsilon);
            params.mapped_rows = uint32_t(has_update);
            params.output_offset = uint32_t(bf16);
            params.output_stride = f16_mix ? 4097u : paired_normal ? 4096u : 0u;
            params.block_stride = compact ? 2u : uint32_t(keep_rotation);

            packed.bind({r, has_update ? previous.view : r, views[2], gain, rot,
                         has_update ? previous_gate.view : r, views[6], views[7], normal}, 3);
            packed.record(device_.commands, 3, prep, params, 1, tokens);
        } else {
            hc.record(device_.commands, 0, hc.prepare, shape, streams, tokens);
            compute_barrier();
            if (d.uses_signs) record_rotation(packed, 0, d, fused_down, keep_rotation);
        }
        if (rotated_injection)
            packed.record(device_.commands, 1, packed.prepare, j, j.columns / 512, tokens);
        const auto up_rows = expands_up ? bind_expanded_rows(packed, 2, u) : ScratchView{};
        if (d.uses_signs || rotated_injection || expands_up)
            compute_barrier();
        record_projection(packed, 0, d, fused_down);
        if (compact) packed.record(device_.commands, 1, compact, j, 1, tokens);
        else if (injection) record_projection(packed, 1, j);
        compute_barrier();
        if (f16_mix) {
            // activation (fp32 low rank -> fp16), then the 128-token tiles of the up projection and mix
            packed.record(device_.commands, 2, f16_activate, u, (tokens + 3) / 4, 1);
            compute_barrier();
            packed.record(device_.commands, 2, f16_mix, u, 64 * ((tokens + 127) / 128), 1);
        } else {
            hc.record(device_.commands, 0, hc.project, shape, (tokens * down.rows + 127) / 128, 1);
            compute_barrier();
            if (m8_mix) {
                auto mix_shape = expanded(u);
                mix_shape.output_stride = paired_normal ? 4096u : 0u;
                packed.record(device_.commands, 2, m8_mix, mix_shape, 64 * ((tokens + 63) / 64), 1);
            } else {
                record_projection(packed, 2, u);
                compute_barrier();
                hc.record(device_.commands, 0, hc.swiglu, shape, (tokens * width + 127) / 128, 1);
            }
        }
        FloatOutput hidden;
        if (resident_hidden) {
            if (upload || gates.buffer) {
                device_.order();
                device_.submit();
            } else {
                device_.end_region();
            }
        } else {
            hidden = finish(*output.buffer, out_bytes);
        }
        FloatOutput carry;
        if (upload) {
            const auto* values = static_cast<const float*>(upload->mapped);
            carry = FloatOutput(values, values + elements);
        }
        std::vector<float> gate_result;
        if (gates.buffer) {
            const auto* gate_data = static_cast<const float*>(gates.buffer->mapped);
            gate_result.assign(gate_data, gate_data + tokens * streams);
        }
        return {std::move(hidden), std::move(carry), std::move(gate_result)};
    }

private:
    shifter_native::cpu_decode::PackedMatrix cpu_matrix(const PackedOperand& operand, uint32_t expert,
                                                      shifter_native::host::ExpertTier::ReadScratch& scratch) const {
        const auto shape = parameters(operand, 1);
        const auto first = binding_.at(operand.weights)[0] == kUnplaced ? size_t(0) : size_t(expert) * operand.rows;
        const auto rows = operand.rows;
        const auto view_host = [&](size_t tensor) -> std::span<const uint8_t> {
            const auto [slab, offset, bytes] = binding_.at(tensor);
            if (slab == kUnplaced) return store_.host_expert_bytes(tensor, expert, scratch);      // this expert's bytes only
            const auto* address = static_cast<const uint8_t*>(buffers_[slab]->mapped);
            if (!address) throw std::runtime_error("missing host expert bank");
            return {address + offset, size_t(bytes)};
        };
        const auto auxiliary = [&](int64_t tensor) -> std::span<const uint8_t> {
            if (tensor < 0) return {};
            const auto [offset, bytes] = extents_.at(tensor);
            if (!tables_) throw std::runtime_error("host tensors are not mapped");
            // CPU expert signs and SIQ codebooks are small and immutable.
            // Do not fault model-file pages inside a live GPU join.
            if (bytes > 4096) return tables_->bytes(offset, bytes);
            auto& cached = cpu_auxiliary_[tensor];
            if (cached.empty()) {
                const auto src = tables_->bytes(offset, bytes);
                cached.assign(src.begin(), src.end());
            }
            return cached;
        };
        const auto experts = view_host(operand.weights);
        const auto scales = view_host(operand.scales);
        if (first + rows > experts.size() / shape.row_stride || first + rows > scales.size() / shape.scale_stride)
            throw std::out_of_range("CPU expert rows are outside their packed bank");
        const int* lookup = nullptr;
        if ((shape.bits==14 || shape.bits==17)) {
            auto [it,inserted] = cpu_books_.try_emplace(std::pair{operand.book,operand.second_book});
            if (inserted) {
                const auto book=auxiliary(operand.book), second=auxiliary(operand.second_book);
                if (book.size() < (shape.bits==17 ? 512u : 4096u) || (shape.bits==17 && second.size()<1024))
                    throw std::invalid_argument("incomplete CPU expert codebook");
                it->second.init(shape.bits,book.data(),second.data());
            }
            if (!it->second.words.empty()) lookup = it->second.words.data();
        }
        return {experts.subspan(first * shape.row_stride, rows * shape.row_stride),
                scales.subspan(first * shape.scale_stride, rows * shape.scale_stride),
                auxiliary(operand.signs), auxiliary(operand.book), auxiliary(operand.second_book),
                shape.columns, rows, shape.row_stride, shape.scale_stride, shape.block_stride, shape.bits, lookup};
    }

    template<class Result = float>
    std::vector<Result> finish_diagnostic(const Buffer& output, uint64_t output_bytes) {
        device_.order();
        device_.submit();
        const auto* values = static_cast<const Result*>(output.mapped);
        return {values, values + output_bytes / sizeof(Result)};
    }

    ScratchPool::Lease operand_buffer(uint64_t bytes, bool host = false) {
        return scratch_buffer(device_, bytes, host);
    }

    // For what stays after the step: the expert planes and their tables.
    ScratchPool::Lease lasting_buffer(uint64_t bytes, bool host = false) {
        return scratch_buffer(device_, bytes, host, true);
    }

    KernelSet& packed_kernels() {
        if (!packed_dispatch_) {
            auto dispatch = std::make_unique<KernelSet>(device_);
            dispatch->open_packed();
            if (dispatch->find("prepare_dense_a8_rotated_r4"))
                dispatch->build_extra("prepare_dense_a8_wide", "prepare_dense_a8_wide");
            if (dispatch->find("prepare_dense_a8_wide"))
                dispatch->build_extra("hc_prepare_protected", "hc_prepare_protected");
            if (dispatch->find("hc_prepare_protected") && shifter_sycl::kernel_known("hc_inject_compact"))
                dispatch->build_extra("hc_inject_compact", "hc_inject_compact");
            dense_panels_.reset();
            f16_gemm_.reset();
            // Xe2: 16-lane fp16 GEMMs with shared-memory staged fragments (dense_f16_gemm16)
            f16_gemm_ = std::make_unique<KernelSet>(device_);
            f16_gemm_->operand_slots(1);
            for (const char* kind : {"b16", "b8"}) {
                f16_gemm_->build_extra(std::string("pack_f16_") + kind, "pack_f16");
                f16_gemm_->build_extra(std::string("mul_f16_k_") + kind, "mul_f16_k");
            }
            f16_gemm_->build_alias("pack_f16_b9", "pack_f16");
            dense_panels_ = std::make_unique<KernelSet>(device_);
            dense_panels_->operand_slots(1);
            // Xe2: 16-lane matrix subgroups with fragment loads straight from device memory (dense_a8_gemm16)
            dense_panels_sg16_ = true;
            if (dense_panels_sg16_) {
                dense_panels_->extra["pack_dense_k"] =
                    dense_panels_->build("pack_dense_k_sg16", "pack_dense_k");
                dense_panels_->extra["mul_dense_k"] =
                    dense_panels_->build("mul_dense_k_sg16", "mul_dense_k");
                dense_panels_->extra["mul_dense_k_ap"] =
                    dense_panels_->build("mul_dense_k_sg16_ap", "mul_dense_k");
            } else {
                for (const auto* entry : {"pack_dense_k", "mul_dense_k"})
                    dense_panels_->build_extra(entry, entry);
            }
            gdn_pair_.reset();
            gdn_pair_ = std::make_unique<KernelSet>(device_);
            gdn_pair_->operand_slots(1);
            gdn_pair_->build_extra("gdn_pair", "gdn_pair");
            packed_dispatch_ = std::move(dispatch);
            moe_dispatch_.reset();
            hc_dispatch_.reset();
        }
        return *packed_dispatch_;
    }

    KernelSet& moe_kernels() {
        if (!moe_dispatch_) {
            auto dispatch = std::make_unique<KernelSet>(device_);
            dispatch->operand_slots(2);
            dispatch->prepare = dispatch->build("moe_logits", "moe_logits");
            {
                const auto kernel = "direct_router_m8";
                dispatch->tiled = dispatch->build(kernel, "moe_logits_gemm");
            }
            dispatch->project = dispatch->build("moe_top8", "moe_top8");
            dispatch->swiglu = dispatch->build("moe_join", "moe_join");
            {
                dispatch->select = dispatch->build("moe_group_routes", "moe_group_routes");
                dispatch->narrow = dispatch->build("moe_make_jobs", "moe_make_jobs");
                dispatch->extra["moe_fast_jobs"] = dispatch->build("moe_make_jobs128", "moe_make_jobs128");
                dispatch->build_extra("moe_join8", "moe_join8");
            }
            moe_dispatch_ = std::move(dispatch);
        }
        return *moe_dispatch_;
    }

    // ---- fused decode MoE block (1..8 tokens): router + top-8, routed/shared gate-up-swiglu, down + join -------------
    struct MoeAux {
        // byte offsets inside the packed small-tensor buffer (see moefuse)
        uint64_t sc_gate, sc_up, sc_down, sc_sg, sc_su, sc_sd, sign_r, sign_sg, sign_su, sign_rd, sign_sd, book_g, book_u,
            book_d, bytes;
    };

    struct MoePack {
        std::unique_ptr<Buffer> buffer;
        MoeAux aux{};
        uint64_t shared_offset{}, shared_bytes{}, router_offset{}, router_plane_offset{};
    };

    static constexpr uint64_t moe_book_bytes(uint32_t bits) { return bits == 12 ? 1024 : bits == 14 ? 4096 : bits == 17 ? 1536 : 0; }
    static MoeAux moe_aux_layout(uint32_t experts, uint32_t gate_bits) {
        MoeAux a{};
        a.sc_gate = 0;
        a.sc_up = uint64_t(experts) * 1024;
        a.sc_down = 2 * uint64_t(experts) * 1024;
        a.sc_sg = a.sc_down + uint64_t(experts) * 4096;
        a.sc_su = a.sc_sg + 1024;
        a.sc_sd = a.sc_su + 1024;
        a.sign_r = a.sc_sd + 4096;
        a.sign_sg = a.sign_r + 2 * 2048;   // the slot of the separate routed-up signs stays unused
        a.sign_su = a.sign_sg + 2048;
        a.sign_rd = a.sign_su + 2048;
        a.sign_sd = a.sign_rd + 512;
        // b12 and b14 rows decode through one book of 1 or 4 KiB each; b17 rows through a 512 B plus a 1 KiB book each.
        const uint64_t book_bytes = moe_book_bytes(gate_bits);
        a.book_g = a.sign_sd + 512;
        a.book_u = a.book_g + book_bytes;
        a.book_d = a.book_g + 8192;         // the down bank's book: past any pair of gate and up books
        a.bytes = a.book_d + 4096;
        return a;
    }

    static constexpr uint32_t grouped_from = 17;           // rows from which routed experts are grouped by expert

    // The grouped prefill kernels: rotated experts of 2,048 inputs and 512 hidden values. The mix of SQ3_K_XL reads row-major banks, the
    // others lanes: resident banks and slots are lanes, a bank staged from host memory is converted before it is read (stage_lanes).
    // `gpu`: the GPU computes every expert of the layer.
    bool grouped_moe_eligible(const KernelSet& packed, const KernelSet& router,
                              const std::array<PackedOperand, 3>& routed, const std::array<PackedOperand, 3>& shared,
                              uint32_t expert_count, bool gpu) const {
        const auto& [gate, up, down] = routed;
        return packed.find("moe_pack_gate") && router.find("moe_fast_jobs") && gate.columns == 2048 &&
               down.columns == 512 &&
               (((gate.bits == 14 || gate.bits == 17) && up.bits == gate.bits && down.bits == 4) ||
                (gpu && moe_fused_eligible(routed, shared, expert_count))) &&
               gate.rows % 128 == 0 && down.rows % 128 == 0 && up.signs == gate.signs && gate.rows == down.columns &&
               gate.signs >= 0 && down.signs >= 0;
    }

    // The fused kernels: 256 experts of 2,048 x 512 and one shared expert of that size.
    bool moe_fused_eligible(const std::array<PackedOperand, 3>& routed, const std::array<PackedOperand, 3>& shared,
                            uint32_t expert_count) const {
        const auto& [gate, up, down] = routed;
        const auto whole = [](const PackedOperand& w, uint32_t rows, uint32_t columns) {
            return w.rows == rows && w.columns == columns && w.first_row == 0 && (w.signs >= 0) == (w.bits != 16) &&
                   (moe_book_bytes(w.bits) == 0 || w.book >= 0) && (w.bits != 17 || w.second_book >= 0);
        };
        return expert_count == 256 && whole(gate, 512, 2048) && whole(up, 512, 2048) && whole(down, 2048, 512) &&
               whole(shared[0], 512, 2048) && whole(shared[1], 512, 2048) && whole(shared[2], 2048, 512) &&
               up.bits == gate.bits && up.signs == gate.signs && shared[1].bits == shared[0].bits && shared[2].bits == shared[0].bits &&
               (moe_standard_formats(routed, shared) || moe_lane_formats(routed, shared));
    }

    // SQ3_K_XL's mix, whose kernels read row-major banks as well as lanes, take the shared expert's SQ8 as given.
    static bool moe_standard_formats(const std::array<PackedOperand, 3>& routed, const std::array<PackedOperand, 3>& shared) {
        return (routed[0].bits == 14 || routed[0].bits == 17) && routed[2].bits == 4 && shared[0].bits == 8;
    }

    // Every other mix runs on the lane kernels alone: gate / up and down each have a kernel of their format, and the shared expert's format
    // is a constant (only the SIQ3.50 and SIQ4.25 gate / up kernels are fixed to an SQ8 shared expert).
    bool moe_lane_formats([[maybe_unused]] const std::array<PackedOperand, 3>& routed,
                          [[maybe_unused]] const std::array<PackedOperand, 3>& shared) const {
        const auto bits = routed[0].bits, down = routed[2].bits, expert = shared[0].bits;
        const bool plain = expert == 4 || expert == 5 || expert == 6 || expert == 8 || expert == 9 || expert == 16;
        return lane_store_ && shifter_lanes::known(bits) && shifter_lanes::known(down) && down != 12 && plain &&
               ((bits != 14 && bits != 17) || expert == 8);
    }

    KernelSet* moe_fused_kernels() {
        if (!moe_fused_dispatch_) {
            auto dispatch = std::make_unique<KernelSet>(device_);
            dispatch->operand_slots(3);
            dispatch->build_extra("moefuse_router", "moe_router");
            // Kernels of the lane layout that are not in the table of bindings: the in-place bank conversion (D67), the stage
            // kernels that gather a cold expert into a lane slot (D72, moerouter_stage_lanes.cpp), and the decode kernels of every format.
            const auto lane_only = [&](const std::string& name) {
                dispatch->build_alias(name, "moe_router");
            };
            for (const auto bits : shifter_lanes::formats) {
                for (const auto columns : shifter_lanes::widths) lane_only(shifter_lanes::kernel("moefuse_bank", bits, columns));
                for (const char* stage : {"moe_stage", "moe_stage_placed"})
                    for (const auto columns : shifter_lanes::widths) lane_only(shifter_lanes::kernel(stage, bits, columns));
                for (const char* stage : {"moe_stage_gate_mailbox", "moe_stage_gate_placed_mailbox"}) lane_only(shifter_lanes::kernel(stage, bits, 2048));
                const auto name = std::to_string(bits);
                if (bits != 14 && bits != 17)
                    for (const char* kind : {"_t1", "_split"}) lane_only("moefuse_gate_up_b" + name + kind);
                if (bits != 12)
                    for (const char* kind : {"_t1", "_t1_cpu", "_per_token_bf16"}) lane_only("moefuse_down_join_b" + name + kind);
            }
            dispatch->build_extra("moefuse_router_slots", "moe_router");
            dispatch->build_extra("moe_stage_gate_mailbox", "moe_stage");
            dispatch->build_extra("moe_stage_gate_placed_mailbox", "moe_stage");
            dispatch->build_extra("moe_rotate_wide_mailbox", "moe_rotate_wide");
            dispatch->build_extra("moe_stage", "moe_stage");
            dispatch->build_extra("moe_stage_placed", "moe_stage");
            dispatch->build_extra("moefuse_down_join_t1_cpu", "moe_down_join");
            dispatch->build_extra("moefuse_router_pack", "moe_router_pack");
            // widths 2..8: 512 threads, LDS exchanges instead of lane shuffles (bit-identical results), grid 33 + tokens (+ carriers)
            for (const char* name : {"moefuse_router_tt2", "moefuse_router_tt4", "moefuse_router_tt8"})
                    if (shifter_sycl::kernel_known(std::string(name)))
                        dispatch->build_extra(name, "moe_router");
            dispatch->extra["moefuse_gate_up_b14"] =
                dispatch->build("moefuse_gate_up_b14_compact", "moe_gate_up");
            dispatch->extra["moefuse_gate_up_b17"] =
                dispatch->build("moefuse_gate_up_b17_compact", "moe_gate_up");
            dispatch->extra["moefuse_down_join"] =
                dispatch->build("moefuse_down_join_compact", "moe_down_join");
            if (!consistent_decode_)
                dispatch->build_extra("moe_rotate_wide", "moe_rotate_wide");
            // The single-token specialization preserves the generic reduction
            // order. Keep consistent multi-width verification on its own path.
            if (!consistent_decode_)
                dispatch->build_extra("moefuse_router_wide", "moe_router");
            for (const std::string key : {"moefuse_gate_up_b14_t1", "moefuse_gate_up_b17_t1"}) {
                const auto name = !consistent_decode_ ? key + "_direct" : key;
                const auto chosen = dispatch->build(name, "moe_gate_up");
                dispatch->extra[key] = chosen;
            }
            dispatch->build_extra("moefuse_down_join_t1", "moe_down_join");
            dispatch->build_extra("moefuse_down_join_per_token", "moe_down_join");
            {
                dispatch->build_extra("moefuse_gate_up_b14_routes", "moe_gate_up");
                dispatch->build_extra("moefuse_gate_up_b17_routes", "moe_gate_up");
                dispatch->build_extra("moe_rotate_gate_output", "moe_rotate_gate_output");
                // Xe2: per-route gate/up on the XMX engines (16-lane subgroups, FP16 DPAS, lane = row)
                // for b14 only: on the b17 layers the table-lookup kernel is faster in the model (2026-12-17 A/B at width 8, 23.95 ms with
                // XMX versus 21.95 ms without)
                // Speculative verification and prefix replay must use the
                // same gate/up arithmetic at every width. The XMX paths
                // reduce in a different order from the scalar paths.
                if (consistent_decode_) {
                    constexpr std::array names{"moefuse_gate_up_b14_xmxd", "moefuse_gate_up_b17_xmxd"};
                    if (std::all_of(names.begin(), names.end(), [&](const char* name) {
                            return shifter_sycl::kernel_known(std::string(name));
                        })) {
                        for (const char* name : names)
                            dispatch->build_extra(name, "moe_gate_up_xmx");
                    }
                    constexpr std::array fast_names{"moe_pack_router_matrix", "moe_router_matrix",
                        "moefuse_gate_up_b14_xmxd_packed", "moefuse_gate_up_b17_xmxd_packed",
                        "moe_rotate_gate_output_bf16", "moefuse_down_join_per_token_bf16"};
                    if (fast_verifier_ && std::all_of(fast_names.begin(), fast_names.end(), [&](const char* name) {
                            return shifter_sycl::kernel_known(std::string(name));
                        })) {
                        dispatch->build_extra("moe_pack_router_matrix", "moe_pack_router_matrix");
                        dispatch->build_extra("moe_router_matrix", "moe_router_matrix");
                        for (const char* name : {"moefuse_gate_up_b14_xmxd_packed", "moefuse_gate_up_b17_xmxd_packed"})
                            dispatch->build_extra(name, "moe_gate_up_xmx");
                        if ((device_.optimized_verification)) {
                            for (const char* name : {"moefuse_gate_up_b14_split", "moefuse_gate_up_b17_split"}) {
                                if (shifter_sycl::kernel_known(std::string(name)))
                                    dispatch->build_extra(name, "moe_gate_up_xmx");
                            }
                        }
                        dispatch->build_extra("moe_rotate_gate_output_bf16", "moe_rotate_gate_output");
                        dispatch->build_extra("moefuse_down_join_per_token_bf16", "moe_down_join");
                    }
                }
                if (!consistent_decode_) {
                    // D73: widths 2..8 of the SYCL engine route through the matrix router (one XMX router and the plane gate
                    // instead of the tt2/tt4/tt8 routers): 192.2 -> 198.4 tok/s at w2, 320.7 -> 329.2 at w4, 488.0 -> 510.1 at w8,
                    // and the same arithmetic as the verification window.
                    dispatch->build_extra("moe_pack_router_matrix", "moe_pack_router_matrix");
                    dispatch->build_extra("moe_router_matrix", "moe_router_matrix");
                    const auto optional = [&](const std::string& name, const char* entry, uint32_t subgroup) {
                        if (shifter_sycl::kernel_known(name))
                            dispatch->build_extra(name, entry);
                    };
                    for (const unsigned width : {2u, 4u, 8u})
                        optional("moefuse_router_tt" + std::to_string(width) + "_packed", "moe_router", 32);
                    for (const char* name : {"moefuse_gate_up_b14_split", "moefuse_gate_up_b17_split"}) optional(name, "moe_gate_up_xmx", 16);      // steps of 9 rows and more
                    for (const char* name : {"b14_xmxd", "b14_xmxp", "b14_xmxp2", "b17_xmxd", "b17_xmxp"})
                        optional(std::string("moefuse_gate_up_") + name + "_packed", "moe_gate_up_xmx", 16);
                    optional("moe_rotate_gate_output_lds", "moe_rotate_gate_output", 32);
                    optional("moe_rotate_gate_output_bf16", "moe_rotate_gate_output", 32);
                    optional("moefuse_down_join_per_token_bf16", "moe_down_join", 32);
                    // expert-batched routed tiles (XDEDUP) for both formats
                    if (shifter_sycl::kernel_known("moefuse_gate_up_b14_xmx"))
                        dispatch->build_extra("moefuse_gate_up_b14_xmx", "moe_gate_up_xmx");
                    for (const char* name : {"moefuse_gate_up_b14_xmxd", "moefuse_gate_up_b17_xmxd"})
                        if (shifter_sycl::kernel_known(name))
                            dispatch->build_extra(name, "moe_gate_up_xmx");
                    // plane layout of the gate / up banks
                    for (const char* plane_name : {"moefuse_gate_up_b14_xmxp", "moefuse_gate_up_b14_xmxp2", "moefuse_gate_up_b17_xmxp"})
                        if (shifter_sycl::kernel_known(std::string(plane_name)))
                            dispatch->build_extra(plane_name, "moe_gate_up_xmx");
                    for (const char* convert_name : {"moefuse_bank_planes", "moefuse_bank_planes17"})
                        if (shifter_sycl::kernel_known(std::string(convert_name)))
                            dispatch->build_extra(convert_name, "moe_bank_planes");
                }
            }
            moe_fused_dispatch_ = std::move(dispatch);
        }
        if (moe_fused_dispatch_ && moe_rows_ != 16 && !consistent_decode_) {
            const auto name = "moefuse_join_" + std::to_string(moe_rows_);
            if (!moe_fused_dispatch_->find(name))
                moe_fused_dispatch_->build_extra(name, "moe_down_join");
        }
        return moe_fused_dispatch_.get();
    }

    static constexpr uint64_t router_plane_bytes = 272 * 2048 * sizeof(uint16_t);     // the optional matrix view of the router rows

    // The layout of a pack, and the end of its row-major router rows.
    std::pair<MoePack, uint64_t> plan_moe_pack(uint32_t experts, const std::array<PackedOperand, 3>& routed,
                                                   const std::array<PackedOperand, 3>& shared) const {
        MoePack pack;
        pack.aux = moe_aux_layout(experts, routed[0].bits);
        pack.shared_offset = aligned(pack.aux.bytes, 256);
        for (const auto& part : shared) pack.shared_bytes += uint64_t(part.rows) * rows_stride(part);
        pack.router_offset = aligned(pack.shared_offset + pack.shared_bytes, 256);
        const uint64_t end = pack.router_offset + uint64_t(experts + 1) * 2048 * sizeof(uint16_t);   // bf16 rows
        return {std::move(pack), end};
    }

    // Small tensors of one layer packed into one buffer (scales, signs, codebooks, shared-expert weights, router rows),
    // built once from the resident weights with device copies.
    const MoePack& moe_pack(KernelSet& fused, size_t gate_weights, size_t shared_gate_weights, uint32_t experts,
                            const std::array<PackedOperand, 3>& routed, const std::array<PackedOperand, 3>& shared) {
        const auto found = moe_packs_.find(routed[0].weights);
        if (found != moe_packs_.end()) return found->second;
        std::array<uint64_t, 3> shared_size;                 // gate, up, down rows of the shared expert, one after the other
        for (size_t i = 0; i < 3; ++i) shared_size[i] = uint64_t(shared[i].rows) * rows_stride(shared[i]);
        auto [pack, router_end] = plan_moe_pack(experts, routed, shared);
        const auto& aux = pack.aux;
        const uint64_t router_bytes = router_end - pack.router_offset;
        const auto router_plane = fused.find("moe_pack_router_matrix");
        constexpr uint64_t plane_bytes = router_plane_bytes;
        make_room(device_, router_end + 256 + plane_bytes);
        const auto allocate = [&](uint64_t bytes) {
            auto buffer = std::make_unique<Buffer>(device_, bytes, Place::card);
            return buffer;
        };
        if (router_plane) {
            const auto matrix_offset = aligned(router_end, 256);
            try {
                pack.buffer = allocate(matrix_offset + plane_bytes);
                pack.router_plane_offset = matrix_offset;
            } catch (const std::runtime_error&) {
                // The row-major router remains usable if the optional matrix view cannot be allocated.
            }
        }
        if (!pack.buffer) pack.buffer = allocate(router_end);
        device_.begin();
        const auto copy = [&](const View& source, uint64_t target, uint64_t bytes) {
            if (source.range < bytes) throw std::invalid_argument("MoE decode pack source is too small");
            const Region region{source.offset, target, bytes};
            device_.commands->copy(pack.buffer->handle, source.base, &region, 1);
        };
        const uint64_t e = experts;
        if (!staged_weights_) {
            copy(view(routed[0].scales, e * 512 * 2), aux.sc_gate, e * 512 * 2);
            copy(view(routed[1].scales, e * 512 * 2), aux.sc_up, e * 512 * 2);
            copy(view(routed[2].scales, e * 2048 * 2), aux.sc_down, e * 2048 * 2);
        } // Slot scales are gathered from live physical planes.
        const std::array<std::array<uint64_t, 4>, 3> own{{{aux.sc_sg, 1024, aux.sign_sg, 2048}, {aux.sc_su, 1024, aux.sign_su, 2048},
                                                              {aux.sc_sd, 4096, aux.sign_sd, 512}}};
        for (size_t i = 0; i < 3; ++i) {
            const auto& [scales, scale_bytes, signs, sign_bytes] = own[i];
            if (shared[i].bits == 16) {           // BF16: unit scales and no rotation (moefuse_common.h, PLAIN_SIGN)
                device_.commands->fill(pack.buffer->handle + scales, scale_bytes, 0x3f803f80u);
                device_.commands->fill(pack.buffer->handle + signs, sign_bytes, 0x02020202u);
            } else {
                copy(view(shared[i].scales, scale_bytes), scales, scale_bytes);
                copy(view(static_cast<size_t>(shared[i].signs), sign_bytes), signs, sign_bytes);
            }
        }
        copy(view(static_cast<size_t>(routed[0].signs), 2048), aux.sign_r, 2048);
        copy(view(static_cast<size_t>(routed[2].signs), 512), aux.sign_rd, 512);
        const auto books = [&](const PackedOperand& w, uint64_t target) {
            if (w.bits == 17) {
                copy(view(static_cast<size_t>(w.book), 512), target, 512);
                copy(view(static_cast<size_t>(w.second_book), 1024), target + 512, 1024);
            } else if (const auto bytes = moe_book_bytes(w.bits)) copy(view(static_cast<size_t>(w.book), bytes), target, bytes);
        };
        books(routed[0], aux.book_g);
        books(routed[1], aux.book_u);
        books(routed[2], aux.book_d);
        for (size_t i = 0, at = pack.shared_offset; i < 3; at += shared_size[i++]) copy(view(shared[i].weights, shared_size[i]), at, shared_size[i]);
        {   // router rows: fp32 in the model, bf16 in the pack (one small dispatch per layer, at first use)
            const View rows = view(gate_weights, e * 2048 * sizeof(float));
            const View gate = view(shared_gate_weights, 2048 * sizeof(float));
            const View out{pack.buffer->handle, pack.router_offset, router_bytes};
            fused.bind12({rows, gate, rows, rows, rows, rows, rows, rows, out, rows, rows, rows}, 2);
            struct PackArgs { uint32_t tokens, flags, route_base, copy_router, reserved, xpf_chunks; };
            fused.record(device_.commands, 2, fused.find("moefuse_router_pack"), PackArgs{experts, 0, 0, 0, 0, 0},
                         uint32_t((uint64_t(experts + 1) * 1024 + 255) / 256), 1);
            if (pack.router_plane_offset) {
                const View matrix{pack.buffer->handle, pack.router_plane_offset, plane_bytes};
                fused.bind12({rows, gate, rows, rows, rows, rows, rows, rows, matrix, rows, rows, rows}, 1);
                fused.record(device_.commands, 1, router_plane, PackArgs{}, uint32_t(plane_bytes / 1024), 1);
            }
        }
        device_.order();
        device_.submit();
        return moe_packs_.emplace(routed[0].weights, std::move(pack)).first->second;
    }

    // Plane copies of the b14 / b17 gate / up banks (layout and kernel: moefuse, routedTileXmxD with XPLANE): the 16 rows of a tile
    // interleaved by dword, so a dword gather of the 16 lanes of the XMX kernel reads one 64-byte line. Built at the first decode that uses
    // them (one GPU dispatch per bank, 115 / 143 MB each, on a submission of its own: also fine while a graph is captured); the row-major banks
    // stay for width one. Returns null when the copy is unavailable (no kernel, no memory).
    struct MoePlanes {
        std::unique_ptr<Buffer> gate, up;
        uint64_t bytes{};
        bool single_book{};      // gate and up codebooks are identical: the kernel keeps one table in shared memory (8 workgroups per core)
    };
    // D67: the lane store. With it enabled (the full card of the SYCL engine) every layer's gate / up / down banks are converted ONCE, in
    // place, to the lane layout of the native prefill GEMM ([block of 16 rows][iteration][dword][row]); the shim runs the "_lanes" twin of
    // every kernel bound to such a bank, the native session's GEMM reads the same bytes, and no plane copy or per-prompt repack exists.
    bool lane_store_ = false;
    std::map<size_t, MoePlanes> lane_layers_;      // key: gate weights tensor; the sentinel MoePlanes carries single_book only (no buffers)

    // The conversion kernel and the bytes of one row of each bank of a layer of 256 experts, any format of expert_lanes.h (gate / up of
    // 512 x 2048, down of 2048 x 512). Throws for anything else.
    struct LaneShape {
        std::array<std::string, 3> kernel;
        std::array<uint64_t, 3> row_bytes;
    };
    LaneShape lane_shape(KernelSet& fused, uint32_t experts, const std::array<PackedOperand, 3>& routed) const {
        LaneShape shape;
        for (size_t i = 0; i < 3; ++i) {
            const auto& w = routed[i];
            const uint32_t rows = i < 2 ? 512 : 2048, columns = i < 2 ? 2048 : 512;
            if (experts != 256 || !shifter_lanes::known(w.bits) || w.rows != rows || w.columns != columns || w.first_row || routed[1].bits != routed[0].bits)
                throw std::runtime_error("the lane expert store needs 256 experts with gate/up banks of 512 x 2048 and down banks of 2048 x 512");
            shape.kernel[i] = shifter_lanes::kernel("moefuse_bank", w.bits, columns);
            shape.row_bytes[i] = shifter_lanes::row_bytes(w.bits, columns);
            if (!fused.find(shape.kernel[i]) || rows_stride(w) != shape.row_bytes[i])
                throw std::runtime_error("the lane expert store needs the lane conversion kernels and the standard row strides");
        }
        return shape;
    }

    // The book of an SIQ300 or SIQ350 bank as bytes.
    std::vector<uint8_t> lane_book_bytes(const PackedOperand& w) {
        const auto bytes = moe_book_bytes(w.bits);
        const auto v = view(static_cast<size_t>(w.book), bytes);
        auto staging = storage_buffer(device_, bytes, true);
        device_.run_isolated([&](Recording* cmd) {
            const Region region{v.offset, 0, bytes};
            cmd->copy(staging->handle, v.base, &region, 1);
        });
        const auto* data = static_cast<const uint8_t*>(staging->mapped);
        return std::vector<uint8_t>(data, data + bytes);
    }

    // Whether gate and up of an SIQ300 or SIQ350 layer share one book (the fused stage and the lane kernels read one).
    bool lane_single_book(const std::array<PackedOperand, 3>& routed) {
        return shifter_lanes::signed_book(routed[0].bits) &&
               (routed[0].book == routed[1].book || lane_book_bytes(routed[0]) == lane_book_bytes(routed[1]));
    }

public:
    // Diagnostic: how many distinct experts the last layer of the last pass read, and how many tokens chose each. `wide`: a pass of 9 to 32 rows.
    std::vector<uint32_t> last_expert_masks(bool wide) {
        const std::lock_guard lock(device_.execution);
        const auto& scratch = wide ? moe_wide_scratch_ : moe_scratch_;
        if (!scratch) return {};
        constexpr uint64_t words = 1024;            // moefuse::REC_*, moefuse::wide::REC_* (kernels/moefuse_common.h)
        auto staging = storage_buffer(device_, words * 4, true);
        device_.copy_isolated(scratch->handle, staging->handle, words * 4);
        const auto* data = static_cast<const uint32_t*>(staging->mapped);
        const uint32_t count = std::min(data[wide ? 544 : 137], 256u), masks = wide ? 832 : 204;
        std::vector<uint32_t> tokens;
        for (uint32_t i = 0; i < count && masks + i < words; ++i) tokens.push_back(uint32_t(__builtin_popcount(data[masks + i])));
        return tokens;
    }

private:
    const MoePlanes* lane_layer(KernelSet& fused, uint32_t experts, const std::array<PackedOperand, 3>& routed) {
        if (!lane_store_) return nullptr;
        const auto found = lane_layers_.find(routed[0].weights);
        if (found != lane_layers_.end()) return &found->second;
        const auto shape = lane_shape(fused, experts, routed);
        const auto& kernels = shape.kernel;
        MoePlanes layer;
        layer.single_book = lane_single_book(routed);
        struct LaneArgs { uint32_t blocks, flags, route_base, copy_router, reserved, xpf_chunks; };
        for (size_t i = 0; i < 3; ++i) {
            const uint64_t bytes = uint64_t(experts) * routed[i].rows * shape.row_bytes[i];
            const auto bank = view(routed[i].weights, bytes);
            const auto table = shifter_lanes::signed_book(routed[i].bits)
                ? view(static_cast<size_t>(routed[i].book), moe_book_bytes(routed[i].bits)) : bank;
            fused.bind12({bank, table, bank, bank, bank, bank, bank, bank, bank, bank, bank, bank}, 2);
            const uint32_t blocks = uint32_t(bytes / (16 * shape.row_bytes[i]));
            device_.run_isolated([&](Recording* cmd) {
                fused.record(cmd, 2, fused.find(kernels[i]), LaneArgs{blocks, 0, 0, 0, 0, 0}, std::min(blocks, 4096u), (blocks + 4095) / 4096);
            });
            device_.gpu->lane_bank(bank.base + bank.offset, bytes);
        }
        return &lane_layers_.emplace(routed[0].weights, std::move(layer)).first->second;
    }
    const MoePlanes* moe_planes(KernelSet& fused, uint32_t experts, const std::array<PackedOperand, 3>& routed) {
        const uint32_t bits = routed[0].bits;
        if (const auto* lanes = lane_layer(fused, experts, routed)) return lanes;     // the banks themselves are the planes
        if (moe_planes_failed_ || (bits != 14 && bits != 17) || routed[1].bits != bits || experts != 256) return nullptr;
        const auto found = moe_planes_.find(routed[0].weights);
        if (found != moe_planes_.end()) return &found->second;
        const auto convert = fused.find(bits == 14 ? "moefuse_bank_planes" : "moefuse_bank_planes17");
        if (!convert || !fused.find(bits == 14 ? "moefuse_gate_up_b14_xmxp" : "moefuse_gate_up_b17_xmxp") ||
            (bits == 14 && !fused.find("moefuse_gate_up_b14_xmxp2"))) return nullptr;
        const uint64_t row_bytes = bits == 14 ? 896 : 1088;
        if (rows_stride(routed[0]) != row_bytes || rows_stride(routed[1]) != row_bytes) return nullptr;
        MoePlanes planes;
        planes.bytes = uint64_t(experts) * 512 * row_bytes;
        try {
            planes.gate = storage_buffer(device_, planes.bytes, false);
            planes.up = storage_buffer(device_, planes.bytes, false);
        } catch (const std::exception&) {
            moe_planes_failed_ = true;      // out of device memory: the remaining layers keep the row-major kernels
            return nullptr;
        }
        const auto read_book = [&](int64_t tensor) {
            const auto v = view(static_cast<size_t>(tensor), 4096);
            auto staging = storage_buffer(device_, 4096, true);
            device_.run_isolated([&](Recording* cmd) {
                const Region region{v.offset, 0, 4096};
                cmd->copy(staging->handle, v.base, &region, 1);
            });
            const auto* data = static_cast<const uint8_t*>(staging->mapped);
            return std::vector<uint8_t>(data, data + 4096);
        };
        planes.single_book = bits == 14 && (routed[0].book == routed[1].book || read_book(routed[0].book) == read_book(routed[1].book));
        const auto convert_bank = [&](const PackedOperand& w, Buffer& out) {
            const auto in = view(w.weights, planes.bytes);
            const View out_view{out.handle, 0, planes.bytes};
            fused.bind12({in, in, in, in, in, in, in, in, out_view, in, in, in}, 2);
            struct PlaneArgs { uint32_t tokens, flags, route_base, copy_router, reserved, xpf_chunks; };
            const uint32_t dwords = uint32_t(planes.bytes / 4);
            device_.run_isolated([&](Recording* cmd) {
                fused.record(cmd, 2, convert, PlaneArgs{dwords, 0, 0, 0, 0, 0}, 4096, (dwords + (1u << 20) - 1) >> 20);
            });
        };
        convert_bank(routed[0], *planes.gate);
        convert_bank(routed[1], *planes.up);
        return &moe_planes_.emplace(routed[0].weights, std::move(planes)).first->second;
    }

    void project_cpu_routes(const std::array<PackedOperand, 3>& routed, unsigned expert_count,
                            const shifter_native::experts::ExpertRequest& request) {
                using Stage = shifter_native::experts::CpuExpertWorker::Stage;
        shifter_native::host::ExpertTier::ReadScratch scratch;
        cpu_worker_.run(request, expert_count, routed[0].columns, routed[0].rows, routed[0].signs == routed[1].signs,
            true, expert_lanes_, cpu_expert_silu_,
            [&](uint32_t expert) {
                return shifter_native::cpu_decode::RoutedExpert{cpu_matrix(routed[0], expert, scratch),
                    cpu_matrix(routed[1], expert, scratch), cpu_matrix(routed[2], expert, scratch)};
            },
            [](Stage) {});
    }

    FloatOutput moe_decode_fused(KernelSet& fused, size_t gate_weights, size_t shared_gate_weights,
                                 uint32_t experts, const std::array<PackedOperand, 3>& routed,
                                 const std::array<PackedOperand, 3>& shared, uint32_t tokens,
                                 const DeviceRows& input, DeviceRows& output, const PackedOperand* prefetch = nullptr, bool slots = false, bool assist = false) {
        runs_.ran("experts", "fused", nullptr, routed[0].bits, routed[2].bits, shared[0].bits);
        const uint64_t hidden_bytes = uint64_t(tokens) * 2048 * sizeof(float);
        const auto source = activation_input({}, &input, hidden_bytes);
        const auto result = activation_output(&output, hidden_bytes);
        const auto& pack = moe_pack(fused, gate_weights, shared_gate_weights, experts, routed, shared);
        if (!moe_scratch_) {
            const uint64_t scratch_bytes = 143360 * sizeof(uint32_t);
            moe_scratch_ = storage_buffer(device_, scratch_bytes, false);
            device_.begin();
            device_.commands->fill(moe_scratch_->handle, scratch_bytes);
            device_.order();
            device_.submit();
        }
        const uint64_t e = experts;
        const auto full = [&](const PackedOperand& w) {
            auto bank = w;
            bank.rows *= slots ? expert_slot_caches_.at(routed[0].weights).quota : experts;
            return view(w.weights, uint64_t(bank.rows) * rows_stride(w));
        };
        const View scratch{moe_scratch_->handle, 0, moe_scratch_->capacity};
        const View shared_view{pack.buffer->handle, pack.shared_offset, pack.shared_bytes};
        const bool lane_formats = !moe_standard_formats(routed, shared);      // kernels named by format, lane layout only
        const View aux_view{pack.buffer->handle, 0, pack.aux.bytes};
        const View router_view{pack.buffer->handle, pack.router_offset, (e + 1) * 2048 * sizeof(uint16_t)};
        // Cross-layer prefetch: the router's carriers also touch the first `xpf_bytes` of the next layer's big projection.
        View xpf_view = source.view;
        uint32_t xpf_chunks = 0;
        if (prefetch && moe_carriers_router_ && 0ull) {
            const auto params = parameters(*prefetch, 1);
            const uint64_t total = (uint64_t(params.row_offset) + params.rows) * params.row_stride;
            xpf_view = view(prefetch->weights, total);
            xpf_chunks = uint32_t(std::min<uint64_t>(0ull, total) / 2048);
        }
        const bool fast_verify = ((consistent_decode_ && fast_verifier_) || device_.wide_decode) && pack.router_plane_offset;      // ordinary steps of 9 rows and more too
        const auto matrix_router = pack.router_plane_offset && (fast_verify || (!consistent_decode_ && tokens > 1)) && tokens <= decode_rows()
            ? fused.find("moe_router_matrix") : KernelRef{};
        const View router_plane{pack.buffer->handle, pack.router_plane_offset, 272 * 2048 * sizeof(uint16_t)};
        auto* cache = slots ? &expert_slot_caches_.at(routed[0].weights) : nullptr;
        const View table = slots ? View{cache->directory_io->handle,0,slot_directory_words*sizeof(unsigned)} : xpf_view;
        std::array<View, 12> views{full(routed[0]), full(routed[1]), full(routed[2]), shared_view,
                                                     aux_view, matrix_router ? router_plane : router_view, source.view, scratch, result.view,
                                                     xpf_view, xpf_view, xpf_view};
        if (slots) views[10] = table;
        const bool mailbox = assist && tokens == 1 && can_use_mailbox(fused);
        unsigned request = 0;
        if (mailbox) {
            request = prepare_mailbox(routed);
            views[11] = {mailbox_->handle, 0, mailbox_bytes};
        } else if (assist) {
            if (!cache->host_input) cache->host_input = lasting_buffer(hidden_bytes, true);
            if (!cache->host_result) cache->host_result = lasting_buffer(hidden_bytes, true);
            views[11] = {cache->host_result->handle, 0, hidden_bytes};
        }
        // width >= 2 on a b14 layer: the plane copies of the gate / up banks and their expert-batched kernel
        // (b14 from width 3: width 2 is faster on the row-major banks; b17 from width 5: below that the old routes kernel is as fast or faster)
        static const uint32_t plane_from_b14 = 3u;
        static const uint32_t plane_from_b17 = 5u;
        if (lane_store_ && !slots) lane_layer(fused, experts, routed);      // D67: convert before any dispatch of this layer is recorded
        const MoePlanes* planes = !lane_formats && tokens >= (routed[0].bits == 14 ? plane_from_b14 : plane_from_b17) ? moe_planes(fused, experts, routed) : nullptr;
        const char* plane_name = !planes ? nullptr : routed[0].bits == 17 ? "moefuse_gate_up_b17_xmxp" :
            planes->single_book ? "moefuse_gate_up_b14_xmxp" : "moefuse_gate_up_b14_xmxp2";
        const KernelRef plane_gate = plane_name && tokens <= 8 ? fused.find(plane_name) : KernelRef{};      // it knows the routing record of 8 rows only
        if (plane_gate && planes->gate) {
            views[0] = {planes->gate->handle, 0, planes->bytes};
            views[1] = {planes->up->handle, 0, planes->bytes};
        }
        if (tokens > 8) {
            // the scratch of the wide kernels: moefuse::wide::WORDS of kernels/moefuse_common.h (allocated by the first wide step)
            constexpr uint64_t wide_bytes = uint64_t(1052800) * sizeof(uint32_t);
            const bool wide = matrix_router && fast_verify && !slots && lane_store_;
            if (!wide) throw std::logic_error("wide verification needs the SYCL engine, the lane experts and the matrix router");
            if (!moe_wide_scratch_) moe_wide_scratch_ = storage_buffer(device_, wide_bytes, false);
            views[7] = {moe_wide_scratch_->handle, 0, moe_wide_scratch_->capacity};
        }
        if (native_noting()) {
            using namespace shifter_sycl::native::pass;
            if (slots || assist || !matrix_router || tokens != uint32_t(native_list_->list.rows())) {
                native_list_->list.hole("experts from slots, with the CPU or without the matrix router");
            } else {
                const auto at = [&](const View& v) { return address_of(v.base, v.offset); };
                if (!native_list_->expert_scratch) native_list_->expert_scratch = native_scratch(expert_scratch_size());
                native_list_->list.experts({at(views[0]), at(views[1]), at(views[2]), at(shared_view), at(aux_view), at(router_plane),
                                            routed[0].bits, routed[2].bits, lane_formats ? shared[0].bits : 0,
                                            uint64_t(routed[0].rows) * rows_stride(routed[0]),
                                            uint64_t(routed[2].rows) * rows_stride(routed[2]), pack.aux.bytes,
                                            reinterpret_cast<const float*>(at(source.view)), reinterpret_cast<float*>(at(result.view)),
                                            reinterpret_cast<uint32_t*>(native_list_->expert_scratch)});
            }
        }
        for (size_t set = 0; set < 3; ++set) fused.bind12(views, set);
        if (mailbox) {
            // The rotation that joins the CPU request copies its result
            // into width-one device scratch before the final expert join.
            constexpr uint64_t cpu_reply_offset = (106496 + 9 * 512) * sizeof(uint32_t);
            auto down_views = views;
            down_views[11] = {scratch.base, scratch.offset + cpu_reply_offset, hidden_bytes};
            fused.bind12(down_views, 2);
        }
        struct Args { uint32_t tokens, flags, route_base, copy_router, reserved, xpf_chunks; };
        // Width one: the router dispatch (logits with all loads in flight, split rotation) ends before the shared expert's 3 MiB
        // prefetch of the carriers does, so they only stretch it (+1.0 tok/s without); other widths keep the tuned count.
        const uint32_t router_carriers = tokens == 1 ? 0u : moe_carriers_router_,
                       gate_carriers = slots || lane_formats ? 0 : 0u;
        // Ordinary decode computes each H512 exactly once per assignment.
        // Verification keeps the same gate completion path at every width.
        const auto wide = tokens == 1 && !consistent_decode_ ? fused.find("moe_rotate_wide") : KernelRef{};
        const Args args{tokens, 1u, 0, 0, router_carriers, xpf_chunks};
        // Wide width-one router: one rotation workgroup per sign vector (flags bit 4) instead of one workgroup for all of them.
        const bool router_split = tokens == 1 && !consistent_decode_;
        const Args router_args{tokens, (router_split ? 17u : 1u) | (assist ? 32u : 0u), 0, 0, router_carriers, xpf_chunks};
        const uint32_t shared_bits = lane_formats ? shared[0].bits : 0;
        const Args gate_args{tokens, wide ? 0u : 1u, 0, shared_bits, gate_carriers, 0};
        Args down_args = args;
        down_args.copy_router = shared_bits;
        const uint32_t join_rows = tokens == 1 && !consistent_decode_ ? moe_rows_ : 16;
        // The down launch may rotate the gate/up output itself (kernels/moefuse_down_xmx.h): the rotation's launch is then left out, or, where forms
        // are compared, recorded with the same flag and empty in the forms that need none.
        bool down_rotates = false, rotation_launch = true;
        down_rotates = lane_store_ && !slots && !assist && !lane_formats && tokens >= (consistent_decode_ ? 1u : 2u) && tokens <= 8 && join_rows == 16 && routed[2].bits == 4 &&
                       moefuse::down_may_rotate();
        rotation_launch = !down_rotates || moefuse::down_forms() > 1;
        if (lane_formats && lane_store_ && !slots && !assist && join_rows == 16 && tokens >= 2 && tokens <= 32 && moefuse::down_int8_format(routed[2].bits, shared_bits)) {
            down_rotates = true; rotation_launch = false;      // above 8 rows: moefuse_down_int8_wide.cpp, the same arithmetic
        }
        if (tokens > 8 && !lane_formats && routed[2].bits == 4 && moefuse::down_may_rotate() && moefuse::down_form().int8) {
            down_rotates = true; rotation_launch = false;      // moefuse_down_int8_wide.cpp: the arithmetic of the narrower passes
        }
        if (down_rotates) down_args.flags |= moefuse::ROTATE_HERE;
        const auto narrow = join_rows == 16 ? KernelRef{} : fused.find("moefuse_join_" + std::to_string(join_rows));
        if (join_rows != 16 && !narrow) throw std::runtime_error("missing narrow MoE join kernel");
        device_.begin();
        compute_barrier();
        const auto recorded = device_.replay_region((!assist || mailbox) && replay_decode(tokens), [&] {
            gpu::Done* routed_ready = nullptr;
            uint64_t ticket = 0;
            const auto single_router = slots ? fused.find("moefuse_router_slots") : tokens == 1 ?
                fused.find("moefuse_router_wide") : KernelRef{};
            const char* router_name = tokens <= 2 ? "moefuse_router_tt2" : tokens <= 4 ? "moefuse_router_tt4" : "moefuse_router_tt8";
            const auto router512 = tokens > 1 ? fused.find(router_name) : KernelRef{};
            const std::string gate_kernel = "moefuse_gate_up_b" + std::to_string(routed[0].bits);
            const std::string down_kernel = lane_formats ? "moefuse_down_join_b" + std::to_string(routed[2].bits) : "moefuse_down_join";
            const std::string dedup_name = gate_kernel + "_xmxd";
            // Expert-batched kernels use distinct jobs from the router record.
            const auto xmx_dedup_gate = consistent_decode_ || (tokens > 1 && (routed[0].bits == 14 || tokens >= 6))
                ? fused.find(dedup_name) : KernelRef{};
            const auto split_gate = (fast_verify || (lane_formats && tokens > 1)) && !plane_gate ? fused.find(gate_kernel + "_split") : KernelRef{};
            const auto xmx_gate = lane_formats ? split_gate : plane_gate ? plane_gate : xmx_dedup_gate ? xmx_dedup_gate :
                tokens > 1 ? fused.find(gate_kernel + "_xmx") : KernelRef{};

            const auto packed_router = router512 && tokens <= 8 && !consistent_decode_
                ? fused.find(std::string(router_name) + "_packed") : KernelRef{};
            const auto packed_gate = split_gate ? split_gate :
                (packed_router || fast_verify) && (plane_gate || xmx_dedup_gate)
                ? fused.find((plane_gate ? std::string(plane_name) : dedup_name) + "_packed") : KernelRef{};
            const auto rotate_lds = router512 && !consistent_decode_ ? fused.find("moe_rotate_gate_output_lds") : KernelRef{};
            // The standalone MoE replay reads the original FP32 scratch layout.
            const auto rotate_bf16 = (rotate_lds || fast_verify)
                ? fused.find("moe_rotate_gate_output_bf16") : KernelRef{};
            const auto down_bf16 = rotate_bf16 ? fused.find(down_kernel + "_per_token_bf16") : KernelRef{};
            if (down_rotates && !(xmx_gate && down_bf16)) {       // another gate or down kernel: the rotation keeps its launch
                down_rotates = false; rotation_launch = true;
                down_args.flags &= ~moefuse::ROTATE_HERE;
            }
            const auto rotate_gate = down_bf16 ? rotate_bf16 : rotate_lds ? rotate_lds : fused.find("moe_rotate_gate_output");
            // diagnostic: touch one word per <KiB> of this layer's gate / up banks before the router (translation caches)
            if (static const char* touch = nullptr; touch && tokens > 1) {
                const uint32_t stride = uint32_t(std::atoi(touch)) * 1024u;
                const uint32_t count = uint32_t(std::min<uint64_t>(views[0].range, views[1].range) / stride);
                fused.record(device_.commands, 1, fused.find("touch_pages"), Args{0, stride, count, 0, 0, 0}, (count + 255) / 256, 1);
                compute_barrier();
            }
            if (matrix_router) {
                fused.record(device_.commands, 0, matrix_router, router_args, 17 + 3 * tokens, 1);
            } else {
                fused.record(device_.commands, 0, single_router ? single_router : packed_gate ? packed_router :
                             router512 ? router512 : fused.find("moefuse_router"),
                             router_args, (single_router ? 33 + (router_split ? 3 : tokens) :
                                           router512 ? 33 + tokens : 65 + tokens) + router_carriers, 1);
            }
            compute_barrier();
            shifter_native::experts::schedule_decode(
                [&] {
                    if (slots) {
                        if (assist && !mailbox) {
                            // Signal only the router prefix. Submit the remaining
                            // resident work before inspecting the cold rank.
                            device_.order();
                            Region copy{source.view.offset, 0, hidden_bytes};
                            device_.commands->copy(cache->host_input->handle, source.view.base, &copy, 1);
                            device_.order();
                            if (async_routes_) {
                                device_.ensure_route_timeline();
                                if (!route_pool_) route_pool_ = std::make_unique<shifter_native::TaskPool>(
                                    shifter_native::TaskPoolOptions{1, 40});
                                ticket = device_.route_serial + 1;
                                device_.kick(ticket);
                                device_.route_serial += 2;
                                enqueue_route(*cache, routed, ticket);
                            } else {
                                drain_routes();
                                routed_ready = &device_.done[device_.slot];
                                device_.kick();
                            }
                            device_.begin();
                        }
                    }
                },
                [&] {
                    if (slots) {
                        // Sets 1 and 2 retain the fused expert banks.
                        // Only set 0 is rebound after the router. Each rank owns one
                        // transient slot, so simultaneous cold selections never alias.
                        // Issue the cold down-bank gather and gate/up without a
                        // dependency. Only the later join needs the down weights.
                        for (unsigned phase=0; phase<3; ++phase) {
                            if (phase == 2) compute_barrier();
                            const bool scales = phase == 1;
                            auto stage = views;
                            unsigned stride[3];
                            for (int j=0;j<3;++j) {
                                const auto index=scales ? routed[j].scales : routed[j].weights;
                                const auto [slab, offset, size]=binding_.at(index);
                                stride[j]=unsigned(size/experts/16);
                                if (slab == kUnplaced) store_.gather_views(index, stage.data(), j);   // chunk views of the pool
                                else
                                stage[j]={buffers_[slab]->handle,offset,size};
                                stage[3+j]={cache->planes.at(index)->handle,0,size/experts*cache->quota};
                            }
                            stage[6]=aux_view;
                            stage[7]=scratch;
                            if (limited()) stage[11]={cache->place_io->handle,0,256*4};
                            const bool publish = mailbox && phase == 0;
                            if (publish) {
                                // The gate-only variant has no down-bank output or
                                // packed-scales output. Use those bindings for the mailbox.
                                stage[5] = source.view;
                                stage[6] = views[11];
                            }
                            std::string stage_name = publish ? (limited() ? "moe_stage_gate_placed_mailbox" : "moe_stage_gate_mailbox")
                                                             : (limited() ? "moe_stage_placed" : "moe_stage");
                            uint32_t stage_x = scales ? 2 : 32, stage_z = 1;
                            if (cache->lanes && !scales) {
                                // D72: the slots of this layer are lanes: the code phases gather AND re-encode each 16-row block (the
                                // scale phase is unchanged). An SIQ300 or SIQ350 bank's book takes the
                                // binding of a source the phase does not read.
                                if (phase == 0) {
                                    if (shifter_lanes::signed_book(routed[0].bits)) stage[2] = view(static_cast<size_t>(routed[0].book), moe_book_bytes(routed[0].bits));
                                    stage_name = shifter_lanes::kernel(stage_name, routed[0].bits, 2048);
                                    stage_x = 8; stage_z = 2;        // gate and up: 32 blocks of 16 rows each, four per work-group
                                } else {
                                    if (shifter_lanes::signed_book(routed[2].bits)) stage[0] = view(static_cast<size_t>(routed[2].book), moe_book_bytes(routed[2].bits));
                                    stage_name = shifter_lanes::kernel(stage_name, routed[2].bits, 512);
                                    stage_x = 32;                     // down: 128 blocks of 16 rows, four per work-group
                                }
                            }
                            fused.bind12(stage,0);
                            const auto stage_kernel = fused.find(stage_name);
                            if (!stage_kernel) throw std::runtime_error("missing expert stage kernel " + stage_name);
                            fused.record(device_.commands,0,stage_kernel,
                                Args{cache->quota - cache->transient,stride[0],stride[2],publish ? request : phase,
                                store_.block_words(), store_.per_chunk()},stage_x,8,stage_z);
                        }
                    }
                },
                [&] {
                    const auto single_token = tokens == 1 ? fused.find(gate_kernel + "_t1") : KernelRef{};
                    const auto by_route = tokens > 1 ? fused.find(gate_kernel + "_routes") : KernelRef{};
                    if (xmx_gate) {
                        // K split of a routed 16-row tile over S subgroups (see moe_gate_up_xmx): few routes still fill the GPU
                        // The split-projection kernel uses two subgroups per output
                        // tile and retains the existing shared-expert launch shape.
                        const uint32_t split = split_gate ? 2u : 1u;
                        const Args xmx_args{tokens, split, 0, shared_bits, 0, 0};
                        fused.record(device_.commands, 1, packed_gate ? packed_gate : xmx_gate, xmx_args,
                                     4 * split, 8 * tokens + 8 / split + 0u);
                        if (rotation_launch) {
                            compute_barrier();
                            Args rotate_args = args;
                            if (down_rotates) rotate_args.flags = down_args.flags;
                            fused.record(device_.commands, 1, rotate_gate, rotate_args, (9 * tokens + 3) / 4, 1);
                        }
                    } else if (by_route) {
                        fused.record(device_.commands, 1, by_route, args, 128, 9 * tokens);
                        compute_barrier();
                        fused.record(device_.commands, 1, rotate_gate, args, (9 * tokens + 3) / 4, 1);
                    } else {
                        fused.record(device_.commands, 1, single_token ? single_token : fused.find(gate_kernel),
                                     gate_args, 128, 8 * tokens + 1 + (gate_carriers ? 1 : 0));
                    }
                    compute_barrier();
                    if (wide) {
                        // The CPU owns no GPU intermediate to rotate. Its group
                        // waits for the reply while the other groups rotate.
                        const auto rotation = mailbox ? fused.find("moe_rotate_wide_mailbox") : wide;
                        auto rotation_args = args;
                        rotation_args.flags |= request << 16;
                        fused.record(device_.commands, 1, rotation, rotation_args, 9, 1);
                        compute_barrier();
                    }
                },
                [&] {
                    if (assist && !mailbox) {
                        device_.kick();
                        if (ticket) {
                            // The preceding gate/up submission runs independently.
                            // Only the batch containing down/join consumes the result.
                            device_.join_after = ticket + 1;
                        } else {
                            const auto wait = std::chrono::steady_clock::now();
                            routed_ready->wait();
                            device_.host_wait_ns += std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-wait).count();
                            ++device_.host_wait_count;
                            account_route(run_route(*cache, routed));
                        }
                        device_.begin();
                        device_.order();
                    }
                    const auto single_down = tokens == 1 && !(fast_verify && down_bf16)
                        ? fused.find(down_kernel + (assist ? "_t1_cpu" : "_t1")) : KernelRef{};
                    const auto per_token = down_bf16 ? down_bf16 : tokens > 1 ? fused.find(down_kernel + "_per_token") : KernelRef{};
                    const auto down = narrow ? narrow : single_down ? single_down : per_token ? per_token : fused.find(down_kernel);
                    fused.record(device_.commands, 2, down, down_args, 2048 / join_rows, per_token ? tokens : 1);
                });
        }, &fused, views, args, gate_args, routed[0].bits, join_rows, slots, request);
        if (slots)
            device_.order();

        if (binding_mlp_ && tokens == 1 && pending_hc_ && recorded &&
            binding_epoch_ == device_.buffer_epoch->load() && result.view.base == binding_views_[1] &&
            source.view.base == binding_views_[3])
            mlp_commands_[binding_layer_] = {binding_views_, binding_epoch_, pending_hc_, recorded,
                                            routed[0].weights, slots, request, routed};
        binding_mlp_ = false;
        device_.end_region();
        return {};
    }

    struct NativeList {
        NativeList(int rows, int layers, int engram_layer) : list(rows, layers, engram_layer) {}
        shifter_sycl::native::pass::Collected list;
        std::vector<ScratchPool::Lease> scratch;        // held until the list is dropped
        std::byte *mixer_scratch = nullptr, *gdn_scratch = nullptr, *expert_scratch = nullptr;
        // Noted in front of the region that they belong to.
        std::byte* attention_scratch = nullptr;
        uint32_t* table = nullptr;
        std::vector<shifter_sycl::native::pass::CollectedSlice> index, key, value;
        const DeviceRows *index_input = nullptr, *ngrams = nullptr, *mixed = nullptr;
        uint32_t columns = 0;                               // of the n-gram rows
        std::pair<const float*, const float*> update{};     // the pending update that the Engram layer applies, and its gates
    };
    std::unique_ptr<NativeList> native_list_;

    static std::byte* address_of(std::byte* buffer, uint64_t offset = 0) {
        return buffer + offset;
    }
    static float* rows_of(const DeviceRows& rows) { return reinterpret_cast<float*>(address_of(rows.buffer->handle)); }
    std::byte* native_scratch(size_t bytes) {
        native_list_->scratch.push_back(operand_buffer(bytes));
        return address_of(native_list_->scratch.back()->handle);
    }
    bool native_noting() const { return native_list_ && native_list_->list.in_layer(); }

    // In front of the present GDN half layer, without the device's lock (native_state takes it).
    void native_note_gdn(GdnState& state, const std::array<PackedOperand, 5>& weights, uint32_t slot, const DeviceRows* input,
                         const DeviceRows* output, bool sigmoid, float norm_epsilon) {
        using namespace shifter_sycl::native::pass;
        if (!native_noting()) return;
        auto& list = native_list_->list;
        const auto s = state.native_state(slot);
        auto w = native_gdn_weights(state, weights);
        if (!s || !w || !input || !output) return list.hole("GDN half layer without state, operands or device rows");
        w->taps = s->taps;
        w->control_gain = s->control_gain;
        w->gain = s->gain;
        w->resident = true;                         // no staged operand (native_gdn_weights) and no expert off the card (gate)
        auto window = gdn_step(s->places, s->frontier, uint32_t(list.rows())).window;
        window.input = rows_of(*input);
        window.output = rows_of(*output);
        window.query_scale = s->query_scale;
        window.epsilon = s->epsilon;
        window.norm_epsilon = norm_epsilon;
        window.sigmoid = sigmoid;
        window.tree = device_.window_tree;
        if (!native_list_->gdn_scratch) native_list_->gdn_scratch = native_scratch(gdn_scratch_size(list.rows()));
        list.gdn(*w, window, reinterpret_cast<float*>(native_list_->gdn_scratch));
    }

    // ---- the regions of attention.h and head.h. These run under the device's lock.

    std::byte* native_address(size_t tensor, uint64_t bytes) const {
        const auto v = view(tensor, bytes);
        return address_of(v.base, v.offset);
    }
    // Rows of a bank with scales of two bytes, `stride` bytes a row, from the bank's first row.
    shifter_sycl::native::pass::CollectedProjection native_bank(const PackedOperand& w, uint64_t stride) const {
        const uint64_t stored = uint64_t(w.first_row) + w.rows;
        return {native_address(w.weights, stored * stride), native_address(w.scales, stored * 2),
                w.signs >= 0 ? native_address(size_t(w.signs), w.columns) : nullptr, w.first_row};
    }
    bool native_staged(const PackedOperand& w) const {
        return staged_weights_ || staged_views_.contains(w.weights) || staged_views_.contains(w.scales) || (w.signs >= 0 && staged_views_.contains(size_t(w.signs)));
    }

    // A single projection: a piece of the index projection, of the Engram key or value, or the output head.
    void native_note_projection(const PackedOperand& w, uint32_t region, bool in_order, const DeviceRows* input, const DeviceRows* output,
                                uint32_t output_stride, uint32_t output_offset) {
        auto& n = *native_list_;
        const bool usable = in_order && input && output && !native_staged(w);
        if (region == 1 || region == 4) {
            if (!native_noting() || !usable || w.bits != 16) return n.list.hole("an index or Engram projection that is not BF16 rows on the card");
            const shifter_sycl::native::pass::CollectedSlice piece{
                native_address(w.weights, (uint64_t(w.first_row) + w.rows) * w.columns * 2) + uint64_t(w.first_row) * w.columns * 2, output_offset, w.rows};
            if (region == 1) {
                if (output_stride != 640 || w.columns != 2048) return n.list.hole("an index projection of another shape");
                n.index_input = input;
                n.index.push_back(piece);
                return;
            }
            if (output_stride != 8192 && output_stride != 2048) return n.list.hole("an Engram projection of another shape");
            (output_stride == 8192 ? n.key : n.value).push_back(piece);
            n.ngrams = input;
            n.columns = w.columns;
            // The state's own layer comes next and does not know the store. The store owns the device, so `this` outlives the call.
            device_.native_engram = [this](PleState& state, const DeviceRows& residual, uint32_t rows, uint32_t first_row, uint32_t slot) {
                device_.native_engram = nullptr;
                if (native_list_) native_note_engram(state, residual, rows, first_row, slot);
            };
            return;
        }
        if (region != 3) return n.list.hole("a projection that no native region knows");
        if (!usable || output_stride || output_offset || input != n.mixed || w.columns != 2048 || w.bits != 6)
            return n.list.hole("an output head that is not SQ6 rows on the card, or whose logits go to the host");
        n.list.output({native_bank(w, w.columns / 32 * 26), w.rows, w.bits, rows_of(*output)},
                      reinterpret_cast<float*>(native_scratch(shifter_sycl::native::pass::head_scratch_size(n.list.rows()))));
    }

    void native_note_engram(const PleState& state, const DeviceRows& residual, uint32_t rows, uint32_t first_row, uint32_t slot) {
        auto& n = *native_list_;
        shifter_sycl::native::pass::CollectedEngram e;
        if (!native_noting() || residual.bf16 || rows != uint32_t(n.list.rows()) || first_row || !n.ngrams || !state.native_state(slot, rows, e))
            return n.list.hole("an Engram layer whose window cannot be repeated");
        e.columns = n.columns;
        e.key = std::move(n.key);
        e.value = std::move(n.value);
        e.residual = rows_of(residual);
        e.pending = n.update.first;
        e.pending_gates = n.update.second;
        e.ngrams = rows_of(*n.ngrams);
        n.list.engram(e, reinterpret_cast<float*>(native_scratch(shifter_sycl::native::pass::engram_scratch_size(n.list.rows()))));
    }

    // In front of the present attention half layer; its index projection and index update have been recorded (and noted) already.
    void native_note_attention(std::span<ProtectedAttentionState* const> states, const std::array<PackedOperand, 4>& weights, uint32_t rotary, float theta,
                               float epsilon, std::span<const QsaIndexState* const> indexes, const DeviceRows* input, const DeviceRows* output) {
        using namespace shifter_sycl::native::pass;
        auto& n = *native_list_;
        const auto pieces = std::exchange(n.index, {});
        const auto* index_input = std::exchange(n.index_input, nullptr);
        if (!native_noting()) return;
        const uint32_t rows = uint32_t(n.list.rows());
        CollectedAttention a;
        bool ok = states.size() == 1 && indexes[0] && input && output && !input->bf16 && index_input == input && !verify_capture_ && !device_.rope_axes.base &&
                  device_.consistent_attention && indexes[0]->native_capacity() == states[0]->capacity_ && states[0]->native_state(rows, a);
        if (ok) indexes[0]->native_state(a.frontier, rows, a, ok);
        for (const auto& w : weights) ok = ok && w.bits == 8 && w.signs >= 0 && !native_staged(w);
        ok = ok && weights[1].signs == weights[0].signs && weights[2].signs == weights[0].signs;
        if (!ok) return n.list.hole("attention without its index, with staged or other weights, image positions or several sequences");
        a.qg = native_bank(weights[0], weights[0].columns);
        a.k = native_bank(weights[1], weights[1].columns);
        a.v = native_bank(weights[2], weights[2].columns);
        a.output = native_bank(weights[3], weights[3].columns);
        a.bits = 8;
        a.index = pieces;
        a.input = rows_of(*input);
        a.output_rows = rows_of(*output);
        a.rotary = rotary;
        a.theta = theta;
        a.epsilon = epsilon;
        a.tree = device_.window_tree;
        if (!n.table) {                             // one table and one scratch for all layers: they start at the same position
            n.scratch.push_back(scratch_buffer(device_, uint64_t(rows) * 16, true));
            n.table = reinterpret_cast<uint32_t*>(address_of(n.scratch.back()->handle));
            n.attention_scratch = native_scratch(attention_scratch_size(a, int(rows)));
        }
        a.table = n.table;
        n.list.attention(a, reinterpret_cast<float*>(n.attention_scratch));
    }

    // In front of the last HyperConnection, which has no injection; the output head follows. Takes the lock as native_note_mixer does.
    void native_note_head_mix(size_t gain, float epsilon, const PackedOperand& down, const PackedOperand& up, const DeviceRows* residual, const DeviceRows* pending,
                              const DeviceRows* gates, const DeviceRows* hidden) {
        const std::lock_guard lock(device_.execution);
        auto& n = *native_list_;
        if (!residual || !hidden || residual->bf16 || bool(pending) != bool(gates) || (pending && pending->update_bf16) || down.columns != 8192 || down.rows != 256 ||
            up.columns != 256 || up.rows != 8192 || down.signs < 0 || down.bits != 8 || up.bits != 8 || native_staged(down) || native_staged(up))
            return n.list.hole("a last HyperConnection that is not SQ8 on the card over fp32 rows");
        n.mixed = hidden;
        n.list.head_mix({native_bank(down, down.columns), native_bank(up, up.columns), reinterpret_cast<const float*>(native_address(gain, uint64_t(down.columns) * 4)),
                         epsilon, 8, rows_of(*residual), pending ? rows_of(*pending) : nullptr, gates ? rows_of(*gates) : nullptr});
    }

    // In front of a present HyperConnection: the layer's first is the one into the token mixer, its second the one into the experts.
    void native_note_mixer(size_t gain, float epsilon, const PackedOperand& down, const PackedOperand& up, const PackedOperand& inject,
                           const DeviceRows& residual, const DeviceRows* pending, const DeviceRows* old_gates, const DeviceRows& hidden,
                           const DeviceRows& gates) {
        using namespace shifter_sycl::native::pass;
        const std::lock_guard lock(device_.execution);
        if (!native_noting()) return;
        if (residual.bf16 || (pending && pending->update_bf16) || staged_weights_)
            return native_list_->list.hole("HyperConnection with a bf16 residual, a bf16 update or staged operands");
        const auto projection = [&](const PackedOperand& w) {
            CollectedProjection p;
            const uint64_t stored = uint64_t(w.first_row) + w.rows;
            const auto codes = view(w.weights, stored * w.columns);
            const auto scales = view(w.scales, stored * 2);
            p.codes = address_of(codes.base, codes.offset);
            p.scales = address_of(scales.base, scales.offset);
            if (w.signs >= 0) {
                const auto signs = view(size_t(w.signs), w.columns);
                p.signs = address_of(signs.base, signs.offset);
            }
            p.first = w.first_row;
            return p;
        };
        if (!native_list_->mixer_scratch) native_list_->mixer_scratch = native_scratch(mixer_scratch_size(native_list_->list.rows()));
        const auto g = view(gain, uint64_t(down.columns) * sizeof(float));
        native_list_->list.mixer({projection(down), projection(inject), projection(up),
                                  reinterpret_cast<const float*>(address_of(g.base, g.offset)), epsilon,
                                  down.bits == up.bits && down.bits == inject.bits ? down.bits : 0, rows_of(residual),
                                  pending ? rows_of(*pending) : nullptr, old_gates ? rows_of(*old_gates) : nullptr, rows_of(hidden),
                                  rows_of(gates), native_list_->mixer_scratch});
    }

    uint64_t rows_stride(const PackedOperand& w) const {
        return parameters(w, 1).row_stride;
    }

    // The decode-sized HyperConnection read chain as three dispatches (prologue, down + injection projection with the
    // activation folded in, up projection + mix); every rounding point of the 8-dispatch chain is kept.
    // The fused HyperConnection chains: four streams of 2,048 values through 256, all projections SQ8 and rotated.
    static bool hc_chain_eligible(uint32_t streams, const PackedOperand& down, const PackedOperand& up,
                                  const std::optional<PackedOperand>& injection) {
        return hc_format(streams, down, up, injection) == 8;
    }
    // The one row format of a mixer of that shape (0: another shape or mixed formats): SQ8 and SQ9 rotated, BF16 plain.
    static uint32_t hc_format(uint32_t streams, const PackedOperand& down, const PackedOperand& up,
                              const std::optional<PackedOperand>& injection) {
        const uint32_t bits = down.bits;
        const auto input = [&](const PackedOperand& w) { return w.bits == bits && (w.signs >= 0) == (bits != 16); };
        return streams == 4 && (bits == 8 || bits == 9 || bits == 16) && input(down) && up.bits == bits && up.signs < 0 &&
               down.rows == 256 && down.columns == 8192 && up.rows == 8192 && up.columns == 256 &&
               (!injection || (input(*injection) && injection->rows == 4)) ? bits : 0;
    }
    // The decode chain of a mixer: SQ8 everywhere, SQ9 and BF16 rows with this engine's own kernels.
    static bool hc_decode_eligible(uint32_t format) {
        return format != 0;
    }

    KernelSet* hc_fused_kernels() {
        if (!hc_fused_dispatch_) {
            auto dispatch = std::make_unique<KernelSet>(device_);
            dispatch->operand_slots(3);
            for (const char* name : {"hcf_prologue", "hcf_project_t1", "hcf_project_t2", "hcf_up_mix_t1", "hcf_up_mix_t2",
                                     "hcf_up_mix_t4", "hcf_up_mix_t8"})
                dispatch->build_extra(name, name);
            dispatch->build_extra("hcf_prologue_wide", "hcf_prologue");
            dispatch->build_extra("hcf_project_direct", "hcf_project_direct");
            if (dispatch->find("hcf_project_direct"))
                dispatch->build_extra("hcf_project_direct_4", "hcf_project_direct");
            // Xe2: the projection of 2..8 tokens on the XMX engines (16 lanes per subgroup)
            dispatch->build_extra("hcf_project_xmx", "hcf_project_xmx");
            dispatch->build_extra("hcf_up_mix_xmx", "hcf_up_mix_xmx");
            // hcf_project_xmx for up to eight rows that also reads the up-mix's weights ahead into L2
            if (dispatch->find("hcf_project_xmx"))
                dispatch->build_alias("hcf_project_xmx_pf", "hcf_project_xmx");
            // and hcf_up_mix_xmx for up to eight rows with cheaper operands (one row: no tiles through local memory)
            if (dispatch->find("hcf_up_mix_xmx"))
                dispatch->build_alias("hcf_up_mix_xmx_v", "hcf_up_mix_xmx");
            for (const std::string bits : {"b9", "b16"}) {
                dispatch->build_alias("hcf_project_" + bits, "hcf_project_xmx");
                dispatch->build_alias("hcf_up_mix_" + bits, "hcf_up_mix_xmx");
            }
            hc_fused_dispatch_ = std::move(dispatch);
        }
        return hc_fused_dispatch_.get();
    }

    std::array<FloatOutput, 3> hyperconnection_fused(
        KernelSet& fused, size_t gain_weights, float epsilon, const PackedOperand& down,
        const PackedOperand& up, const PackedOperand& injection, uint32_t tokens, DeviceRows& residual,
        const DeviceRows* resident_pending, const DeviceRows* resident_old_gates, DeviceRows& resident_hidden,
        DeviceRows& resident_gates, bool has_update) {
        runs_.ran("hyper-connections", "fused", nullptr, down.bits);
        constexpr uint32_t width = 2048, streams = 4, rank = 256, rows8192 = 8192;
        const uint64_t residual_bytes = uint64_t(tokens) * streams * width * sizeof(float);
        const uint64_t hidden_bytes = uint64_t(tokens) * width * sizeof(float);
        const uint64_t gate_bytes = uint64_t(tokens) * streams * sizeof(float);
        const bool plain = down.bits == 16;                              // BF16 rows: no rotation
        const std::string own = down.bits == 8 ? "" : "b" + std::to_string(down.bits);   // SQ9 and BF16 kernels take every width
        const bool shared_rotation = plain || down.signs == injection.signs;
        const auto normalized = operand_buffer(uint64_t(tokens) * rows8192 * sizeof(float));
        const auto rot_down = operand_buffer(uint64_t(tokens) * rows8192 * 2);
        const auto rot_inject = shared_rotation ? ScratchPool::Lease{} : operand_buffer(uint64_t(tokens) * rows8192 * 2);
        const auto rank_rows = operand_buffer(uint64_t(tokens) * rank * sizeof(float));
        const auto output = activation_output(&resident_hidden, hidden_bytes);
        const auto gates = activation_output(&resident_gates, gate_bytes);
        const auto previous = has_update ? activation_input({}, resident_pending, hidden_bytes) : ScratchView{};
        const auto previous_gate = has_update ? activation_input({}, resident_old_gates, gate_bytes) : ScratchView{};
        const View r = rows_view(residual, residual_bytes);
        const View down_codes{rot_down->handle, 0, uint64_t(tokens) * rows8192 * 2};
        const View inject_codes = shared_rotation ? down_codes :
            View{rot_inject->handle, 0, uint64_t(tokens) * rows8192 * 2};
        const View rank_view{rank_rows->handle, 0, uint64_t(tokens) * rank * sizeof(float)};
        const auto d = parameters(down, tokens), j = parameters(injection, tokens), u = parameters(up, tokens);
        const auto dv = projection_views(down, d, r, r, r);
        const auto jv = projection_views(injection, j, r, r, r);
        const auto uv = projection_views(up, u, r, r, r);
        const auto gain = view(gain_weights, uint64_t(down.columns) * sizeof(float));
        const View normalized_view{normalized->handle, 0, uint64_t(tokens) * rows8192 * sizeof(float)};
        // Prefetch carriers (extra workgroups that only read): the prologue touches the weights of the projection that follows it,
        // the projection those of the up-mix. They find the cold weights ~5 us of DRAM latency ahead of their use.
        // On M8 the additional HC reads cost more than they hide at width one.
        // Keep explicit tuning, wider batches and speculative scheduling intact.
        // The same holds for every decode width on Xe2 (graph replay, widths 2-8: 15.5 -> 13.2, 19.5 -> 17.7, 28.3 -> 26.9 ms
        // for 2, 4 and 8 sequences): the carriers stretch the prologue from 12 to 33 us and save the projection ~2 us.
        const bool fast_verify = ((consistent_decode_ && fast_verifier_) || device_.wide_decode) &&
            fused.find("hcf_prologue_wide") && fused.find("hcf_project_xmx") && fused.find("hcf_up_mix_xmx");
        const bool skip_hc = (!consistent_decode_ || fast_verify);
        const uint32_t carriers = skip_hc ? 0u : hc_prefetch_carriers_;
        const uint32_t carriers2 = hc_prefetch_carriers2_ == ~0u ? carriers : hc_prefetch_carriers2_;
        const View sink = hc_sink_view();
        fused.bind12({r, has_update ? previous.view : r, has_update ? previous_gate.view : gates.view, gain,
                      normalized_view, down_codes, inject_codes, dv[2], jv[2], dv[0], jv[0], sink}, 0);
        fused.bind12({dv[0], dv[1], jv[0], jv[1], down_codes, inject_codes, rank_view, gates.view, r, uv[0], uv[1], sink}, 1);
        fused.bind12({uv[0], uv[1], rank_view, normalized_view, output.view, r, r, r, r, r, r, r}, 2);
        struct Args { uint32_t a, b, c, d; };
        const char* up_name = tokens == 1 ? "hcf_up_mix_t1" : tokens == 2 ? "hcf_up_mix_t2" :
                              tokens <= 4 ? "hcf_up_mix_t4" : "hcf_up_mix_t8";
        const bool single = tokens == 1;
        device_.begin();
        device_.order();
        const auto direct = single && !consistent_decode_
                                ? fused.find("hcf_project_direct") : nullptr;
        const auto direct_grouped = direct ? fused.find("hcf_project_direct_4") : nullptr;
        const auto recorded = device_.replay_region(replay_decode(tokens), [&] {
            const auto wide = (plain || !consistent_decode_ || fast_verify)
                                  ? fused.find("hcf_prologue_wide") : nullptr;
            fused.record(device_.commands, 0, wide ? wide : fused.find("hcf_prologue"),
                         Args{tokens, uint32_t(has_update) | (shared_rotation ? 2u : 0u) | (plain ? 4u : 0u),
                              std::bit_cast<uint32_t>(epsilon), carriers}, 4 + carriers, tokens);
            compute_barrier();
            const auto ahead = fused.find("hcf_project_xmx_pf");
            const auto xmx = fast_verify || (!single && !consistent_decode_ && skip_hc)
                ? (ahead ? ahead : fused.find("hcf_project_xmx")) : nullptr;
            if (!own.empty()) {
                fused.record(device_.commands, 1, fused.find(("hcf_project_" + own).c_str()),
                             Args{tokens, d.row_offset, j.row_offset, uint32_t(consistent_decode_)}, 17, 1);
            } else {
                fused.record(device_.commands, 1, xmx ? xmx : direct_grouped ? direct_grouped : direct ? direct :
                             fused.find(single ? "hcf_project_t1" : "hcf_project_t2"),
                             Args{tokens, d.row_offset, j.row_offset, xmx ? uint32_t(fast_verify) : direct ? 0u : carriers2},
                             xmx ? 17u : direct_grouped ? 65u : direct ? 260u : 65 + carriers2, xmx || single ? 1 : (tokens + 1) / 2);
            }
            compute_barrier();
            const auto up_fast = fused.find("hcf_up_mix_xmx_v");
            const auto up_xmx = fast_verify || (!single && !consistent_decode_ && skip_hc)
                ? (up_fast ? up_fast : fused.find("hcf_up_mix_xmx")) : nullptr;
            if (!own.empty()) {
                fused.record(device_.commands, 2, fused.find(("hcf_up_mix_" + own).c_str()),
                             Args{tokens, u.row_offset, uint32_t(consistent_decode_), 0}, 128, 1);
            } else {
                fused.record(device_.commands, 2, up_xmx ? up_xmx : fused.find(up_name),
                             Args{tokens, u.row_offset, uint32_t(up_xmx && fast_verify), 0},
                             up_xmx ? 128u : 512u, 1);
            }
        }, &fused, fused.bound[0], fused.bound[1], fused.bound[2],
           has_update, shared_rotation, down.bits, epsilon, carriers, carriers2, bool(direct), d.row_offset, j.row_offset, u.row_offset);
        if (binding_mlp_) {
            pending_hc_ = (tokens == 1 && has_update && r.base == binding_views_[0] &&
                previous.view.base == binding_views_[1] && gates.view.base == binding_views_[2] &&
                output.view.base == binding_views_[3]) ? recorded : nullptr;
        }
        device_.end_region();
        return {};
    }

    KernelSet& hyperconnection_kernels() {
        if (!hc_dispatch_) {
            auto dispatch = std::make_unique<KernelSet>(device_);
            dispatch->operand_slots(1);
            dispatch->prepare = dispatch->build("hc_norm", "hc_norm");
            dispatch->project = dispatch->build("hc_activate", "hc_activate");
            dispatch->swiglu = dispatch->build("hc_mix", "hc_mix");
            dispatch->probe = dispatch->build("hc_apply", "hc_apply");
            hc_dispatch_ = std::move(dispatch);
        }
        return *hc_dispatch_;
    }

    std::unique_ptr<DeviceRows> make_rows(size_t elements) {
        if (!elements || elements > max_operand / sizeof(float))
            throw std::invalid_argument("invalid device row buffer size");
        auto state = std::make_unique<DeviceRows>();
        state->owner = &device_;
        state->buffer = storage_buffer(device_, elements * sizeof(float), false);
        return state;
    }

    uint32_t input_tokens(std::span<const float> input, const DeviceRows* resident, uint32_t width) const {
        if (!resident) return token_count(input, width);
        const auto elements = resident->buffer->capacity / sizeof(float);
        if (resident->owner != &device_ || !input.empty() || !width || elements % width || elements / width > UINT32_MAX)
            throw std::invalid_argument("invalid resident activation input");
        return static_cast<uint32_t>(elements / width);
    }

    View rows_view(const DeviceRows& rows, uint64_t bytes) const {
        if (rows.owner != &device_ || rows.buffer->capacity != bytes)
            throw std::invalid_argument("resident row geometry mismatch");
        return {rows.buffer->handle, 0, bytes};
    }

    ScratchView activation_input(std::span<const float> input, const DeviceRows* resident, uint64_t bytes) {
        return resident ? ScratchView{{}, rows_view(*resident, bytes)} : upload_view(device_, input);
    }

    ScratchView activation_output(DeviceRows* resident, uint64_t bytes) {
        if (!resident) return scratch_view(device_, bytes, true);
        if (resident->owner != &device_ || resident->buffer->capacity < bytes)
            throw std::invalid_argument("resident output is too small");
        return ScratchView{{}, {resident->buffer->handle, 0, bytes}};
    }

    static uint32_t token_count(std::span<const float> input, uint32_t columns) {
        if (!columns || input.empty() || input.size() % columns || input.size() / columns > UINT32_MAX)
            throw std::invalid_argument("input does not contain complete projection rows");
        return static_cast<uint32_t>(input.size() / columns);
    }

    bool replay_decode(uint32_t tokens) const {
        return tokens == 1 && !consistent_decode_;
    }

    void compute_barrier() {
        device_.order();
    }

    struct DenseKernel {
        KernelRef kernel{};
        uint32_t rows_per_group{};
    };

    // The kernel for one token on SQ6 rows of 2,048 columns (the output head), if this engine has one.
    static KernelRef one_row_format_kernel(const KernelSet& dispatch, const Projection& p) {
        if (p.tokens != 1 || p.mapped_rows || p.scale_stride != 2) return {};
        // project_wave32 has a loop for these rows.
        return shifter_rows::sq6_2048(p.bits, p.columns, p.row_stride, p.block_stride, p.uses_signs) ? dispatch.project_wave32 : KernelRef{};
    }

    // Projections of 2..8 tokens (decode widths): one pass over the weights serves every token.
    DenseKernel dense_decode_kernel(const KernelSet& dispatch, const Projection& p) const {
        // One token: the exact narrow kernels stay for SQ8 (bit-identical, as fast); the wide SQ6 / BF16 matrices
        // (LM head, Engram) stream faster through the cooperative-matrix kernels.
        const bool matrix_single = (consistent_decode_);
        // SQ4, SQ5 and SQ9 rows have one kernel for every width and row count (SQ9 no other: it is expanded to fp16 there)
        if ((p.bits == 4 || p.bits == 5 || p.bits == 9) && p.tokens <= decode_rows() &&
            p.mapped_rows <= 1 && (p.uses_signs || p.bits == 9) && p.scale_stride == 2 && p.columns % 128 == 0 && p.row_stride % 4 == 0)
            if (const auto kernel = dispatch.find("dense_xmx_b" + std::to_string(p.bits))) return {kernel, 16};
        const uint32_t first_tokens = p.bits == 6 || p.bits == 16 || matrix_single ? 1 : 2;
        // The 32 GDN control rows: the DPAS kernel computes them one thread a row with the narrow kernel's arithmetic
        // (dense_xmx.h control_row), so they go into one launch with the layer's projections instead of launches of their own.      // read per recording: an A/B in one load
        if (p.rows == 32 && p.bits == 8 && p.columns == 2048 && p.uses_signs &&
            p.scale_stride == 2 && p.row_stride % 16 == 0 && p.mapped_rows <= 1 && p.tokens >= first_tokens && p.tokens <= decode_rows())
            if (const auto kernel = dispatch.find("dense_xmx_b8")) return {kernel, 16};
        if (p.tokens < first_tokens || p.tokens > decode_rows() || p.mapped_rows > 1 || p.rows < 64)
            return {};
        const auto pick = [&](const char* name, uint32_t rows_per_group) {
            return DenseKernel{dispatch.find(name), rows_per_group};
        };
        if (!dispatch.find("project_dense_b8_wide")) {
            // Xe2 BF16 (Engram) projections: the same DPAS kernel, bf16 -> fp16 weights (dense_xmx WEIGHT_BITS 16)
            if (p.bits == 16 && !p.uses_signs && p.columns % 64 == 0 && p.row_stride >= p.columns * 2 && p.row_stride % 16 == 0 &&
                dispatch.find("dense_xmx_b16"))
                return pick("dense_xmx_b16", 16);
            if (!p.uses_signs || p.scale_stride != 2 || p.row_stride % 16) return {};
            if ((p.tokens >= 2 || matrix_single) && p.columns % 128 == 0) {
                // Xe2: the lane-per-row DPAS kernels stream at the memory rate (dense_xmx)
                if (p.bits == 8 && dispatch.find("dense_xmx_b8"))
                    return pick("dense_xmx_b8", 16);
                if (p.bits == 6 && p.columns == 2048 && p.block_stride == 26 && p.row_stride % 4 == 0 && dispatch.find("dense_xmx_b6"))
                    return pick("dense_xmx_b6", 16);
                if (p.bits == 8 && dispatch.find("gemv_matrix_m8_b8"))
                    return pick("gemv_matrix_m8_b8", 16);
                if (p.bits == 6 && p.columns == 2048 && dispatch.find("gemv_matrix_m8_b6"))
                    return pick("gemv_matrix_m8_b6", 16);
            }
            if (p.bits == 6 && p.columns == 2048 && p.block_stride == 26 && !p.mapped_rows)
                return pick("gemv_mma_sq6", 64);
            if (p.bits == 8 && p.columns % 512 == 0 && (p.columns <= 4096 || p.tokens > 2 || consistent_decode_)) {
                const char* kernel = p.rows >= 2048 && p.columns >= 2048 ? "gemv_mma_int8_w1" :
                                     p.columns % 2048 == 0 ? "gemv_mma_int8_w4" :
                                     p.columns % 1024 == 0 ? "gemv_mma_int8_w2" : "gemv_mma_int8_w1";
                return pick(kernel, 16);
            }
            return {};
        }
        const bool k2048 = p.columns % 2048 == 0;
        switch (p.bits) {
        case 8:
            if (k2048) return p.rows >= 2048 ? pick("project_dense_b8_wide", 32) : pick("project_dense_b8_narrow", 16);
            if (p.columns % 512 == 0) return pick("project_dense_b8_k512", 32);
            if (p.columns % 256 == 0 && p.rows >= 1024) return pick("project_dense_b8_k256", 64);
            return {};
        case 6:
            return k2048 ? pick("project_dense_b6", 32) : DenseKernel{};
        case 16:
            if (!k2048) return {};
            return p.rows >= 2048 ? pick("project_dense_b16_wide", 32) : pick("project_dense_b16_narrow", 16);
        default:
            return {};
        }
    }

    // The rotation of an activation block that feeds the INT8 GEMM is quantised by the same kernel
    // (`prepare_h512_a8`: the same math and rounding as prepare_h512 followed by quantize_a8, so the codes are identical).
    bool fuse_rotation(const KernelSet& dispatch, const Projection& params) const {
        return dispatch.prepare_i8 && dispatch.gemm_i8 && use_int8_gemm(params);
    }

    // `keep_rotated`: some projection of the block cannot use the codes, so the rotated floats are written as well.
    // `bf16_input`: the activations are bf16 pairs ([tokens][columns] 16-bit values), only with the fused kernel.
    void record_rotation(const KernelSet& dispatch, size_t set, const Projection& params, bool fused,
                         bool keep_rotated, bool bf16_input = false) {
        if (!fused) {
            dispatch.record(device_.commands, set, dispatch.prepare, params, params.columns / 512, params.tokens);
            return;
        }
        Projection rotation = params;
        rotation.block_stride = keep_rotated ? 1 : 0;
        if (!bf16_input && protected_dense(params)) {
            dispatch.record(device_.commands, set, protected_prepare(dispatch, params.columns), rotation, 1, params.tokens);
            return;
        }
        // One wave per (token, 512-column group), eight waves per workgroup.
        dispatch.record(device_.commands, set, bf16_input ? dispatch.find("prepare_h512_a8_bf16") : dispatch.prepare_i8,
                        rotation, (params.columns / 512 * params.tokens + 7) / 8, 1);
    }

    // The projection runs on the panel GEMM (pack_dense_k + mul_dense_k): SQ8 rows of 128, fp32 output.
    bool panel_ready(const Projection& packed, bool bf16_output) const {
        const auto params = expanded(packed);
        return dense_panels_ && params.bits == 8 && !bf16_output &&
               params.tokens >= 2048 && params.rows % 128 == 0 && params.columns % 32 == 0 &&
               params.row_stride == params.columns && params.mapped_rows <= 1 &&
               uint64_t(params.rows) * params.columns <= (16u << 20);
    }

    // Fragment-ordered activation codes ([token / 8][k tile][token % 8][32 bytes]) let the 16-lane dense GEMM read every A
    // fragment as one contiguous block. The producer writes the layout its push block names, so the projections that share
    // one set of codes choose together: every consumer that reads them must run on that GEMM (fp32 output).
    template <size_t N>
    void choose_code_layout(std::array<Projection, N>& params, const std::array<size_t, N>& owners,
                            const std::array<bool, N>& fused, const std::array<bool, N>& bf16_output) const {
        for (size_t owner = 0; owner < N; ++owner) {
            if (owners[owner] != owner) continue;
            bool packed = dense_panels_sg16_ && fused[owner];
            for (size_t c = 0; c < N && packed; ++c) {
                if (owners[c] != owner || !use_int8_gemm(params[c])) continue;
                packed = protected_dense(params[c]) && panel_ready(params[c], bf16_output[c]);
            }
            for (size_t c = 0; c < N; ++c)
                if (owners[c] == owner) params[c].code_layout = packed ? 1u : 0u;
        }
    }

    // Record the expansion of packed rows (expands_rows) and bind the set's weights to the result. The reader needs a barrier, and
    // the caller keeps the result until the reader is recorded: the pool may give a released buffer to the next request.
    [[nodiscard]] ScratchView bind_expanded_rows(KernelSet& dispatch, size_t set, const Projection& packed) {
        auto rows = scratch_view(device_, uint64_t(packed.row_offset + packed.rows) * packed.columns);
        auto views = dispatch.bound.at(set);
        const auto signs = views[2];
        views[2] = rows.view;
        dispatch.bind12(views, set);
        dispatch.record(device_.commands, set, dispatch.find("expand_rows_b" + std::to_string(packed.bits)), packed,
                        (packed.rows * (packed.columns / 64) + 255) / 256, 1);
        views[0] = rows.view;
        views[2] = signs;
        dispatch.bind12(views, set);
        return rows;
    }

    // `bf16_output`: the INT8 GEMM stores bf16 instead of fp32 (outputStride / outputOffset multiples of 8).
    void record_projection(KernelSet& dispatch, size_t set, const Projection& packed,
                           bool codes_ready = false, bool bf16_output = false) {
        auto params = packed;
        ScratchView expansion;
        if (packed.bits != 8 && dispatch.gemm_i8 && use_int8_gemm(packed)) {
            params = expanded(packed);
            expansion = bind_expanded_rows(dispatch, set, packed);
            compute_barrier();
        }
        if (dispatch.gemm_i8 && use_int8_gemm(params)) {
            runs_.ran(region_, "int8 matrix", nullptr, packed.bits);
            if (protected_dense(params) && (!bf16_output)) {
                if (!codes_ready) {
                    Projection quantize = params;
                    quantize.uses_signs = 0;
                    quantize.block_stride = 2;
                    dispatch.record(device_.commands, set, protected_prepare(dispatch, params.columns),
                                    quantize, 1, params.tokens);
                    compute_barrier();
                }
                const uint32_t rows = 128;
                const uint32_t tokens = rows / 2;
                const uint32_t tiles = ((params.rows + rows - 1) / rows) * ((params.tokens + tokens - 1) / tokens);
                // Reorder only the live projection. The original SQ8 bank stays available
                // for outlier corrections and decode. Bound the temporary request to 16 MiB.
                const auto panel_bytes = uint64_t(params.rows) * params.columns;
                if (panel_ready(params, bf16_output)) {
                    auto scratch = scratch_view(device_, panel_bytes);
                    auto views = dispatch.bound.at(set);
                    views[2] = scratch.view;  // the activation producer already applied the signs
                    dense_panels_->bind12(views);
                    dense_panels_->record(device_.commands, 0, dense_panels_->find("pack_dense_k"), params,
                                          params.rows / 32, params.columns / 32);
                    compute_barrier();
                    const uint32_t panel_tiles = dense_panels_sg16_
                        ? ((params.rows + 127) / 128) * ((params.tokens + 127) / 128) : tiles;
                    dense_panels_->record(device_.commands, 0,
                                          dense_panels_->find(params.code_layout ? "mul_dense_k_ap" : "mul_dense_k"),
                                          params, panel_tiles, 1);
                    compute_barrier();
                    return;
                }
                dispatch.record(device_.commands, set, dispatch.find(bf16_output ?
                    "project_dense_a8_gemm_bf16" : "project_dense_a8_gemm"), params, tiles, 1);
                return;
            }
            // Quantize the (rotated) activations once, then run the INT8 GEMM with 128 x 128 tiles.
            if (!codes_ready) {
                Projection quantize = params;
                quantize.block_stride = 0;
                dispatch.record(device_.commands, set, dispatch.quantize_i8, quantize, (params.columns + 511) / 512,
                                params.tokens);
                compute_barrier();
            }
            const uint32_t tile = 64;
            const auto wide = params.rows >= 2048 && params.tokens >= 1024 && !bf16_output
                ? dispatch.find("native_m16_i8_gemm_wide") : KernelRef{};
            const uint32_t row_tile = wide ? 128 : tile;
            const uint32_t tiles = ((params.rows + row_tile - 1) / row_tile) * ((params.tokens + tile - 1) / tile);
            const auto kernel = bf16_output ? dispatch.find("project_i8_gemm_bf16") : wide ? wide : dispatch.gemm_i8;
            dispatch.record(device_.commands, set, kernel,
                            params, tiles, 1);
            return;
        }
        if (use_f16_gemm(params)) {
            runs_.ran(region_, "fp16 matrix", nullptr, packed.bits);
            if (f16_gemm_ready(params)) {
                // Convert both operands to plain fp16 matrices, then run the shared-memory staged 128 x 128 tile GEMM.
                constexpr uint32_t tile = 128;
                const uint32_t rows_padded = (params.rows + tile - 1) / tile * tile;
                const uint32_t tokens_padded = (params.tokens + tile - 1) / tile * tile;
                const auto packed_weights = scratch_view(device_, uint64_t(rows_padded) * params.columns * 2);
                const auto packed_acts = scratch_view(device_, uint64_t(tokens_padded) * params.columns * 2);
                auto views = dispatch.bound.at(set);
                views[2] = packed_weights.view;
                views[6] = packed_acts.view;
                f16_gemm_->bind12(views);
                const std::string kind = params.bits == 16 ? "b16" : "b8", pack = params.bits == 9 ? "b9" : kind;
                const uint32_t pack_groups =
                    (std::max(rows_padded, tokens_padded) * (params.columns / 8) + 255) / 256;
                f16_gemm_->record(device_.commands, 0, f16_gemm_->find("pack_f16_" + pack), params, pack_groups, 2);
                compute_barrier();
                f16_gemm_->record(device_.commands, 0, f16_gemm_->find("mul_f16_k_" + kind), params,
                                  (rows_padded / tile) * (tokens_padded / tile), 1);
                compute_barrier();
                return;
            }
            const uint32_t tile = 64;
            const uint32_t tiles = ((params.rows + tile - 1) / tile) * ((params.tokens + tile - 1) / tile);
            dispatch.record(device_.commands, set, params.bits == 16 ? dispatch.gemm_bf16 : dispatch.gemm_f16, params,
                            tiles, 1);
            return;
        }
        if (const auto dense = dense_decode_kernel(dispatch, params); dense.kernel) {
            runs_.ran(region_, "format kernel", nullptr, packed.bits);
            constexpr uint32_t rows_per_slice = 32768;
            std::optional<std::array<View, 12>> unbound;
            // The SQ6 kernel (the output head) converts its activation tiles to fp16 once, into device memory at binding 6
            // (hcdense_xmx.cpp): one buffer of at most 32 tokens of 4,096 columns, kept, as a recorded step replays into it.
            if (dense.kernel == dispatch.find("dense_xmx_b6")) {
                constexpr uint64_t bytes = 32 * 4096 * sizeof(uint16_t);
                if (!head_tiles_) head_tiles_ = storage_buffer(device_, bytes, false);
                unbound = dispatch.bound.at(set);
                auto views = *unbound;
                views[6] = {head_tiles_->handle, 0, bytes};
                dispatch.bind12(views, set);
            }
            dispatch.record(device_.commands, set, dense.kernel, params,
                            (std::min(params.rows, rows_per_slice) + dense.rows_per_group - 1) / dense.rows_per_group, 1,
                            (params.rows + rows_per_slice - 1) / rows_per_slice);
            if (unbound) dispatch.bind12(*unbound, set);
            return;
        }
        const auto head = one_row_format_kernel(dispatch, params);
        // The kernels below take one row or one tile at a time. SQ8 and BF16 have narrow ones made for a decode step.
        // Routed experts in the lane layout have the general kernel's lane version alone.
        const bool lanes = lane_store_ && params.mapped_rows > 1;
        const bool narrow = params.tokens <= 8 && (packed.bits == 8 || packed.bits == 16) && !lanes;
        runs_.ran(region_, head ? "format kernel" : narrow ? "narrow" : "general", head || narrow ? nullptr :
                  params.mapped_rows > 1 ? "the rows are read through a route table" :
                  params.tokens > 8 && params.tokens < 16 ? "9 to 15 rows: too wide for decode, too narrow for the matrix kernels" :
                  "no kernel for this format, shape or device", packed.bits);
        if (dispatch.tiled && params.tokens >= 16 && params.rows >= 64 &&
            params.mapped_rows <= 1 && params.bits != 16 && params.columns % 4 == 0) {
            dispatch.record(device_.commands, set, dispatch.tiled, params, (params.rows + 63) / 64,
                            (params.tokens + 15) / 16);
            return;
        }
        const auto special = dispatch.narrow_by_bits.find(params.bits);
        if (!lanes && (dispatch.narrow || special != dispatch.narrow_by_bits.end()) && params.bits != 16 &&
            params.columns % 4 == 0) {
            constexpr uint32_t rows_per_slice = 32768;
            const uint32_t rows = 4;
            dispatch.record(device_.commands, set,
                            special == dispatch.narrow_by_bits.end() ? dispatch.narrow : special->second, params,
                            (std::min(params.rows, rows_per_slice) + rows - 1) / rows, params.tokens,
                            (params.rows + rows_per_slice - 1) / rows_per_slice);
            return;
        }

        constexpr uint32_t rows_per_slice = 32768;
        const bool use_wave = dispatch.project_wave32 && params.columns % 4 == 0;
        const uint32_t rows_per_group = use_wave ? 4 : 1;
        const uint32_t groups = (std::min(params.rows, rows_per_slice) + rows_per_group - 1) / rows_per_group;
        dispatch.record(device_.commands, set, head ? head : use_wave ? dispatch.project_wave32 : dispatch.project, params, groups,
                        params.tokens, (params.rows + rows_per_slice - 1) / rows_per_slice);
    }

    FloatOutput finish(const Buffer& output, uint64_t output_bytes) {
        device_.order();
        device_.submit();
        const auto* values = static_cast<const float*>(output.mapped);
        return {values, values + output_bytes / sizeof(float)};
    }

    Device device_;
    shifter_native::KernelRuns runs_;
    const char* region_ = "other";      // of the projections being recorded
    std::string path_;
    std::unique_ptr<HostTables> tables_;
    struct DeferredInputs { ScratchPool::Lease embedding_rows, embedding_gains, engram_rows, engram_gains; };
    std::optional<DeferredInputs> deferred_inputs_;
    struct HostRows { ScratchPool::Lease staging; uint64_t bytes{}; };
    std::deque<HostRows> deferred_rows_;        // uploads recorded before their rows are known, in fill order
    HostRows recorded_rows_;
    struct { ScratchPool::Lease index, scores; } recorded_best_;
    struct ScreenedHead {
        PackedOperand head{};
        float margin = 0;
        std::unique_ptr<KernelSet> kernels;
        std::unique_ptr<Buffer> copy, codes, facts, tops, list;
    };
    static View whole(const std::unique_ptr<Buffer>& buffer) { return {buffer->handle, 0, buffer->capacity}; }
    std::unique_ptr<ScreenedHead> screened_head_;
    std::unique_ptr<Buffer> head_tiles_;        // SYCL: the output head's activations as fp16 tiles
    struct RowPrefetch {
        std::vector<int64_t> tokens, history, next;
        std::vector<uint8_t> embedding_rows, engram_rows;
        std::vector<uint32_t> embedding_gains, engram_gains;
        std::exception_ptr error;
        bool armed = false;
    } row_prefetch_;
    RowPrefetchWorker row_prefetch_worker_;
    static constexpr uint32_t kDenseGemmTokens = 16;
public:

    bool consistent_decode_ = false;
    bool fast_verifier_ = false;

    // The folded prepare dispatch quantises the queries (prepare_append_qcodes) and attn_split reads the codes (attn_split_qcodes).

    std::map<size_t, MoePack> moe_packs_;
    std::map<size_t, MoePlanes> moe_planes_;
    bool moe_planes_failed_ = false;
    std::unique_ptr<Buffer> moe_scratch_, moe_wide_scratch_;     // passes of up to 8 tokens; of 9 to 32
    std::unique_ptr<KernelSet> moe_fused_dispatch_;

    std::unique_ptr<KernelSet> hc_fused_dispatch_;

    // Workgroups of prefetch carriers appended to the decode HC prologue and projection dispatches (0 = off).
    // Default 16 (8 is slower than none, 32 gives back half of the gain): the carriers read the next kernel's weights (2 MiB) while the
    // latency-bound prologue / projection run; measured -0.3 ms of a 7.4 ms width-1 step.
    // The fixed graph covers one dense sequence, from the embedded row through
    // the LM head. A different split count changes both grid and constants.
    std::unique_ptr<Recording> graph_;
    std::unique_ptr<Buffer> graph_table_;
    std::unique_ptr<ScratchPool> graph_pool_;
    bool graph_valid_{};
    uint64_t graph_epoch_{}, graph_hits_{}, graph_builds_{};
    uint32_t graph_mode_{};
    std::vector<uint32_t> graph_positions_;      // the frontier of every row at capture time
    std::vector<uint32_t> graph_table_host_;     // the slot table {position, cache base, 0, dense} of every row at capture time
    DecodeInventory graph_stats_{};
    std::vector<const void*> graph_identity_;

    struct ResidentGraph {
        std::unique_ptr<Recording> commands;
        std::unique_ptr<ScratchPool> scratch;
        uint64_t epoch{};
        std::pair<uint32_t, uint32_t> split;
        std::vector<const void*> identity;
        bool ready{};
    };
    std::array<ResidentGraph, 9> verify_graphs_;
    ResidentGraph* verify_capture_{};
    std::unique_ptr<Buffer> verify_table_;
    std::vector<uint32_t> verify_table_host_;
    uint64_t verify_graph_hits_{}, verify_graph_builds_{};
    std::array<ResidentGraph, 2> draft_graphs_;
    ResidentGraph* draft_capture_{};
    uint64_t draft_graph_hits_{}, draft_graph_builds_{};

    py::dict graph_stats() const {
        using namespace pybind11::literals;
        return py::dict("hits"_a=graph_hits_, "builds"_a=graph_builds_,
            "dispatches"_a=graph_stats_.dispatches, "barriers"_a=graph_stats_.barriers,
            "emitted"_a=graph_stats_.emitted, "tables"_a=graph_stats_.slots, "moved"_a=graph_stats_.independent,
            "scratch"_a=graph_pool_ ? graph_pool_->statistics()[0] : 0,
            "verify_hits"_a=verify_graph_hits_, "verify_builds"_a=verify_graph_builds_,
            "draft_hits"_a=draft_graph_hits_, "draft_builds"_a=draft_graph_builds_);
    }

    // Verification rows are consecutive tokens in one sequence. All changing
    // positions are supplied through the device table shared by attention and taps.
    int verify_graph(uint32_t position, uint32_t width, PleState& ple,
                     const std::vector<GdnState*>& gdn, const std::vector<ProtectedAttentionState*>& attn,
                     const std::vector<DeviceRows*>& rows) {
        const std::lock_guard lock(device_.execution);
        if (!device_.batching || device_.capturing() || device_.inventory.commands ||
            !argmax_dispatch_ || !moe_fused_dispatch_ || !position || width < 2 || width > 8 || gdn.size() != 30 || attn.size() != 10 ||
            rows.size() != 10 || !ple.snapshot_armed_ || ple.repeat_ || (gdn.front() && gdn.front()->repeat_) || ple.positions_[0] != position ||
            &ple.device_ != &device_)
            return 0;
        std::vector<const void*> identity{&ple};
        for (const auto* row : rows) {
            if (!row || row->owner != &device_) return 0;
            identity.push_back(row->buffer.get());
        }
        for (const auto* state : gdn) {
            if (!state || &state->device_ != &device_ || !state->snapshot_armed_ ||
                state->positions_[0] != position)
                return 0;
            identity.push_back(state);
        }
        for (const auto* state : attn) {
            if (!state || &state->device_ != &device_ || state->slot_ ||
                state->shape_.frontier != position || width > state->capacity_ - position ||
                !state->dispatch_->find("protected_append_slots") ||
                !state->prepare_->find("prepare_qkv_slots"))
                return 0;
            identity.push_back(state);
        }
        if (!verify_table_) verify_table_ = storage_buffer(device_, 8 * 16, false);
        const auto plan = split_geometry(device_, width, position + width, true);
        const auto split = std::pair{plan.chunk, plan.splits};
        verify_table_host_.assign(width * 4, 0);
        for (uint32_t row = 0; row < width; ++row) {
            verify_table_host_[row * 4] = position + row;
            verify_table_host_[row * 4 + 3] = ~0u;
        }
        device_.begin();
        for (auto* state : gdn) {             // the recorded window stores its state and checkpoint
            state->record_flush(0);
            state->lazy_[0] = {};
        }
        device_.commands->write(verify_table_->handle, verify_table_host_.data(), verify_table_host_.size() * sizeof(uint32_t));
        device_.order();
        auto& graph = verify_graphs_[width];
        const uint64_t epoch = device_.buffer_epoch->load();
        if (graph.ready && graph.epoch == epoch && graph.split == split && graph.identity == identity) {
            graph.epoch = epoch;
            device_.commands->play(*graph.commands);
            ple.positions_[0] += width;
            for (auto* state : gdn) state->positions_[0] += width;
            for (auto* state : attn) state->shape_.frontier += width;
            ++verify_graph_hits_;
            return 2;
        }
        graph.split = split;
        graph.identity = std::move(identity);
        graph.epoch = epoch;
        begin_resident_graph(graph, true);
        verify_capture_ = &graph;
        return 1;
    }

    void begin_resident_graph(ResidentGraph& graph, bool compact) {
        graph.ready = false;
        if (!graph.scratch) graph.scratch = std::make_unique<ScratchPool>();
        if (!graph.commands) graph.commands = std::make_unique<Recording>(*device_.gpu);
        else graph.commands->clear();
        device_.inventory = {};
        device_.inventory.commands = graph.commands.get();
        device_.inventory.compact = compact;
        device_.graph_primary = device_.commands;
        device_.commands = graph.commands.get();
        device_.scratch.swap(graph.scratch);
        device_.scratch->hold = true;
    }

    // The draft block, narrowed head and selector use fixed buffers. The
    // anchor, position and penalties already travel in the Control buffer.
    int draft_graph(const std::vector<DeviceRows*>& buffers, const DeviceRows& head, bool counted) {
        const std::lock_guard lock(device_.execution);
        if (!device_.batching || device_.capturing() || device_.inventory.commands ||
            !d2_dispatch_ || buffers.size() != 8 || head.owner != &device_)
            return 0;
        std::vector<const void*> identity{head.buffer.get()};
        for (const auto* row : buffers) {
            if (!row || row->owner != &device_) return 0;
            identity.push_back(row->buffer.get());
        }
        device_.begin();
        auto& graph = draft_graphs_[counted ? 1 : 0];
        const uint64_t epoch = device_.buffer_epoch->load();
        if (graph.ready && graph.epoch == epoch && graph.identity == identity) {
            device_.commands->play(*graph.commands);
            ++draft_graph_hits_;
            return 2;
        }
        graph.identity = std::move(identity);
        graph.epoch = epoch;
        begin_resident_graph(graph, false);
        draft_capture_ = &graph;
        return 1;
    }

    // One decode step of `positions.size()` sequences (rows 0..W-1 of the step rows, row r = slot slot_ids[r]) as one replayable
    // recorded pass. `gdn` holds the 30 recurrent layers, `attn` / `qsa` the attention states layer-major (layer * W + row).
    // Everything the step reads that changes from token to token lives in device memory: the slot table (rewritten here by one inline
    // update) and the activations written before the call. Returns 2 when the step was replayed, 1 when the caller must now record
    // the layers (finish_graph ends the capture) and 0 when the step cannot use a graph.
    int decode_graph(const std::vector<uint32_t>& positions, uint32_t mode, PleState& ple,
                     const std::vector<GdnState*>& gdn, const std::vector<ProtectedAttentionState*>& attn,
                     const std::vector<QsaIndexState*>& qsa, const std::vector<DeviceRows*>& rows,
                     const std::vector<uint32_t>& slot_ids) {
        const std::lock_guard lock(device_.execution);
        const uint32_t width = static_cast<uint32_t>(positions.size());
        if (!mode || !device_.batching || consistent_decode_ ||
            mode > 3 || device_.capturing() || device_.inventory.commands ||
            !argmax_dispatch_ || !moe_fused_dispatch_ || !width || width > 8 || slot_ids.size() != width || gdn.size() != 30 || attn.size() != size_t(10) * width ||
            rows.size() != (qsa.empty() ? 9 : 10)) return 0;
        // the sparse indexes read their position from the first table entry: one row only
        if (!qsa.empty() && width != 1) return 0;
        // overlapped (mode 3) recording reorders the dispatches of one row
        if (mode == 3 && width != 1) mode = 2;
        for (uint32_t i = 0; i < width; ++i) {
            if (!positions[i]) return 0;
            for (uint32_t j = 0; j < i; ++j) if (slot_ids[j] == slot_ids[i]) return 0;
            if (slot_ids[i] >= ple.positions_.size() || ple.positions_[slot_ids[i]] != positions[i]) return 0;
        }
        if (&ple.device_ != &device_) return 0;
        std::vector<const void*> identity{&ple};
        for (auto id : slot_ids) identity.push_back(reinterpret_cast<const void*>(uintptr_t(id) + 1));
        for (auto* row : rows) {
            if (!row || row->owner != &device_ || row->bf16) return 0;
            identity.push_back(row->buffer.get());
        }
        for (auto* state : gdn) {
            if (!state || &state->device_ != &device_ || state->snapshot_armed_) return 0;
            for (uint32_t i = 0; i < width; ++i)
                if (slot_ids[i] >= state->slots_ || state->positions_[slot_ids[i]] != positions[i] ||
                    !state->projected_[slot_ids[i]]) return 0;
            identity.push_back(state);
        }
        for (uint32_t layer = 0; layer < 10; ++layer) {
            for (uint32_t i = 0; i < width; ++i) {
                auto* state = attn[size_t(layer) * width + i];
                if (!state || &state->device_ != &device_ || state->slot_ != slot_ids[i] ||
                    state->shape_.frontier != positions[i] || positions[i] >= state->capacity_ ||
                    !state->dispatch_->find("protected_append_slots") ||
                    !state->prepare_->find("prepare_qkv_slots")) return 0;
                identity.push_back(state);
            }
        }
        if (!qsa.empty() && qsa.size() != attn.size()) return 0;
        for (auto* index : qsa) {
            if (!index || &index->device_ != &device_ || !index->slot_commit_ || index->failed_ ||
                index->frontier_ != positions[0] || index->next_is_sparse() || index->selection_.buffer ||
                index->selection_arena_ || index->shared_) return 0;
            identity.push_back(index);
        }
        if (!graph_table_) graph_table_ = storage_buffer(device_, 16 * 16, false);
        // The slot table {position, cache base, 0, dense} of every row is the first load of the dependent chain of every
        // attention kernel: it lives in device memory (a read of host memory is a PCIe round trip, slower while the host core
        // sleeps) and is rewritten by one inline update at the start of every step.
        std::vector<uint32_t> table(size_t(width) * 4);
        for (uint32_t i = 0; i < width; ++i) {
            const auto* state = attn[i];
            table[size_t(i) * 4 + 0] = positions[i];
            table[size_t(i) * 4 + 1] = state->arena_ ? uint32_t(uint64_t(state->slot_) * state->cache_bytes_ / sizeof(uint32_t)) : 0;
            table[size_t(i) * 4 + 2] = 0;
            table[size_t(i) * 4 + 3] = ~0u;
        }
        device_.begin();
        device_.commands->write(graph_table_->handle, table.data(), table.size() * sizeof(uint32_t));
        device_.order();
        // The partition of the split-K attention (and so the recorded grids) depends on the longest history only through this pair.
        const auto bucket = [&](const std::vector<uint32_t>& at) {
            const uint32_t count_max = *std::max_element(at.begin(), at.end()) + 1;
            const auto plan = split_geometry(device_, width, count_max, mode >= 2);
            return std::pair{plan.chunk, plan.splits};
        };
        if (graph_valid_ && graph_epoch_ == device_.buffer_epoch->load() &&
            graph_mode_ == mode && bucket(positions) == bucket(graph_positions_) && graph_identity_ == identity) {
            device_.commands->play(*graph_);
            for (uint32_t i = 0; i < width; ++i) ++ple.positions_[slot_ids[i]];
            for (auto* state : gdn)
                for (uint32_t i = 0; i < width; ++i) ++state->positions_[slot_ids[i]];
            for (auto* state : attn) ++state->shape_.frontier;
            for (auto* index : qsa) index->selection_frontier_ = index->frontier_++;
            ++graph_hits_;
            return 2;
        }
        graph_valid_ = false;
        graph_identity_ = std::move(identity);
        graph_mode_ = mode;
        graph_positions_ = positions;
        graph_table_host_ = std::move(table);
        graph_epoch_ = device_.buffer_epoch->load();
        if (!graph_pool_) graph_pool_ = std::make_unique<ScratchPool>();
        if (!graph_) graph_ = std::make_unique<Recording>(*device_.gpu);
        else graph_->clear();
        device_.inventory = {};
        device_.inventory.commands = graph_.get();
        device_.inventory.compact = mode >= 2;
        device_.inventory.overlap = mode == 3;
        device_.graph_primary = device_.commands;
        device_.commands = graph_.get();
        device_.scratch.swap(graph_pool_);
        device_.scratch->hold = true;
        return 1;
    }

    void finish_graph(bool abort) {
        const std::lock_guard lock(device_.execution);
        if (!device_.capturing()) return;
        device_.commands = device_.graph_primary;
        device_.graph_primary = nullptr;
        if (verify_capture_) {
            auto& graph = *verify_capture_;
            verify_capture_ = nullptr;
            device_.scratch.swap(graph.scratch);
            const bool complete = device_.inventory.slots == 10;
            device_.inventory = {};
            if (abort) return;
            if (!complete) throw std::runtime_error("incomplete verification attention capture");
            graph.ready = true;
            ++verify_graph_builds_;
            device_.commands->play(*graph.commands);
            return;
        }
        if (draft_capture_) {
            auto& graph = *draft_capture_;
            draft_capture_ = nullptr;
            device_.scratch.swap(graph.scratch);
            device_.inventory = {};
            if (abort) return;
            graph.ready = true;
            ++draft_graph_builds_;
            device_.commands->play(*graph.commands);
            return;
        }
        device_.scratch.swap(graph_pool_);
        graph_stats_ = device_.inventory;
        device_.inventory = {};
        if (abort) return;
        if (graph_stats_.slots != 10) throw std::runtime_error("incomplete attention capture");
        graph_valid_ = true;
        ++graph_builds_;
        device_.commands->play(*graph_);
    }

    uint32_t moe_rows_ = 16;

    uint32_t hc_prefetch_carriers_ = 16u;
    uint32_t hc_prefetch_carriers2_ = [] {   // the projection dispatch (default: as many as the prologue)
        return ~0u;
    }();
    struct MlpCommands {
        std::array<std::byte*, 4> views;
        uint64_t epoch;
        Recording *hc, *moe;
        size_t bank;
        bool slots;
        unsigned mailbox_ticket;
        std::array<PackedOperand, 3> routed;
    };
    std::unordered_map<uint32_t, MlpCommands> mlp_commands_;
    Recording* pending_hc_{};
    bool binding_mlp_{};
    uint32_t binding_layer_{};
    std::array<std::byte*, 4> binding_views_{};
    uint64_t binding_epoch_{};
    uint64_t replayed_mlp_{};

    // A program owns one immutable set of weights, and one fixed MLP per layer.
    // The old secondary buffers remain owned by Device::replay. A retired scratch
    // allocation invalidates every shortcut, even if the buffer handle is reused.
    bool try_mlp(uint32_t layer, const DeviceRows& residual, DeviceRows& pending,
                 const DeviceRows& gates, const DeviceRows& hidden) {
        const std::lock_guard lock(device_.execution);
        binding_mlp_ = false;
        if (device_.capturing() || !device_.batching || !replay_decode(1) || (!(fused_slots_)) ||
            residual.bf16 || pending.update_bf16 || consistent_decode_) return false;
        const std::array<std::byte*, 4> views{rows_view(residual, 8192 * sizeof(float)).base,
            rows_view(pending, 2048 * sizeof(float)).base, rows_view(gates, 4 * sizeof(float)).base,
            rows_view(hidden, 2048 * sizeof(float)).base};
        const auto epoch = device_.buffer_epoch->load();
        const auto found = mlp_commands_.find(layer);
        // Push constants in a secondary are fixed. Re-record if the order
        // of mailbox visits changed, as it can after a partial batch.
        const auto expected_ticket = mailbox_enabled_ && cpu_experts_enabled_ && mailbox_cpu_misses_ &&
            found != mlp_commands_.end() && found->second.slots ? next_mailbox_ticket() : 0;
        if (found != mlp_commands_.end() && found->second.epoch == epoch &&
            found->second.views == views && found->second.mailbox_ticket == expected_ticket) {
            // Only reuse the graph when its slot directory and placement
            // are still valid. The route selection itself remains dynamic.
            if (found->second.slots) {
                auto it = expert_slot_caches_.find(found->second.bank);
                if (!fused_slots_ || it == expert_slot_caches_.end()) return false;
                auto& c = it->second;
                if (cpu_experts_enabled_ && (!c.cpu_ready ||
                    (!mailbox_enabled_ && miss_rule_.decode_visits))) return false;
                visit_fused_slots(c, found->second.bank);
            }
            if (expected_ticket) prepare_mailbox(found->second.routed);
            if (device_.parts_played >= 7) device_.split_commands();
            device_.begin();
            compute_barrier();
            device_.commands->play(*found->second.hc);
            compute_barrier();
            device_.commands->play(*found->second.moe);
            device_.parts_played += 2;
            if (found->second.slots)
                device_.order();
            device_.end_region();
            ++replayed_mlp_;
            return true;
        }
        binding_mlp_ = true;
        binding_layer_ = layer;
        binding_views_ = views;
        binding_epoch_ = epoch;
        pending_hc_ = nullptr;
        return false;
    }

    // The join geometry also participates in the recorded pass key.
    void set_moe_rows(uint32_t rows) {
        const std::lock_guard lock(device_.execution);
        if (rows != 16 && rows != 2 && rows != 4)
            throw std::invalid_argument("unsupported MoE join tile");
        binding_mlp_ = false;
        graph_valid_ = false;
        mlp_commands_.clear();
        moe_rows_ = rows;
    }

    // Prefetch carriers of the decode MoE block: shared-expert weights in the router dispatch, selected experts' down weights in gate/up.
    uint32_t moe_carriers_router_ = 16u;
    // Bytes of the next layer's first projection that the router's carriers prefetch (cross-layer prefetch, 0 = off).

    std::unique_ptr<Buffer> hc_sink_;
    View hc_sink_view() {
        if (!hc_sink_) {
            hc_sink_ = std::make_unique<Buffer>(device_, 4096, Place::card);
        }
        return {hc_sink_->handle, 0, 4096};
    }

    // Up to ~6,000 tokens the down GEMM costs 27-31 ns/token unsliced (slicing is 1% slower); from ~7,000 it jumps to 43.

    std::unique_ptr<KernelSet> convert_dispatch_;
    std::unique_ptr<KernelSet> tap_dispatch_;
    struct DeferredUpload { DeviceRows* rows; uint64_t offset, bytes; ScratchPool::Lease staging; };
    std::vector<DeferredUpload> deferred_uploads_;      // write_bytes(deferred) ranges waiting for the next d2_run
    std::unique_ptr<KernelSet> d2_dispatch_;   // block drafter kernels (see d2_run)
    std::vector<KernelRef> d2_kernels_;
    std::unique_ptr<KernelSet> head_dispatch_;  // the shared draft head
    KernelRef head_proxy_{}, head_rotate_{}, head_screen_{}, head_refine_{};

private:
    std::unique_ptr<KernelSet> token_dispatch_, argmax_dispatch_;
    std::array<KernelRef, 2> argmax_share_{};     // of argmax_dispatch_: each winner's share of its row
    uint32_t embedding_width_{}, engram_width_{};
    std::unique_ptr<KernelSet> dense_panels_;
    std::unique_ptr<KernelSet> f16_gemm_;
    bool dense_panels_sg16_ = false;   // dense_panels_ holds the 16-lane kernels (128 x 128 tiles)
    std::unique_ptr<KernelSet> gdn_pair_, packed_dispatch_, moe_dispatch_, hc_dispatch_;
    std::vector<std::unique_ptr<Buffer>> buffers_;
    std::vector<std::array<uint64_t, 3>> binding_;
    using StagedWeights = std::map<size_t, ScratchPool::Lease>;
    const StagedWeights* staged_weights_{};
    // D60: the slot placement's bank is one ring per prefill pass, sized from the device budget (expert_prefill.inc pass_bank).

    // D61: on the SYCL engine the ring's slots are whole RAM blocks (one copy per expert; the sg16 kernels take the stride).

#include "expert_prefill.inc"
    bool fused_slots_{true};
    struct ExpertSlotCache {
        ScratchPool::Lease directory_io, host_input, host_result, place_io;   // place_io: block of each expert in the RAM pool
        bool cpu_ready{};
        shifter_native::slots::SlotDirectory directory;
        std::vector<int> forward;
        StagedWeights planes;
        shifter_native::slots::ExpertAdmission admission;
        unsigned transient{};
        uint64_t epoch{};
        size_t key{};
        unsigned quota{};               // physical slots of the planes: residents, spares and transient
        // The slots that experts from RAM pass through, and the expert whose weights each one holds. An expert that stays
        // keeps its slot, and the slot of the expert it replaces joins this list (residency_policy.h, "Admission").
        std::vector<int> staging, staged;
        void reset_staging() {
            staging.resize(transient);
            std::iota(staging.begin(), staging.end(), int(quota - transient));
            staged.assign(transient, -1);
        }
        int stage(unsigned index, uint32_t expert) { staged.at(index) = int(expert); return staging.at(index); }
        [[nodiscard]] int staged_slot(int expert) const {
            const auto at = std::find(staged.begin(), staged.end(), expert);
            return at == staged.end() ? -1 : staging[size_t(at - staged.begin())];
        }
        void admit(const shifter_native::residency::Admission& a) {
            shifter_native::residency::admit(a, forward.data(), directory.owners.data());
            const auto at = size_t(std::find(staging.begin(), staging.end(), a.slot) - staging.begin());
            staging.at(at) = a.victim_slot;
            staged.at(at) = -1;
        }
        std::array<PackedOperand, 3> operands{};   // D72: gate / up / down of the layer (the lane conversion of its slots needs their formats)
        bool lanes{};                              // D72: the code planes hold the lane layout (registered lane banks, see lane_register_slots)
    };
    // D72: the slot banks of a capped layer hold the lane layout of the lane store (lane_store_), the one resident form of a routed bank
    // on every card: the shim runs the "_lanes" twin of every kernel bound to a registered bank, the native prefill GEMM reads the slots in
    // place, and the banks CONVERT ON WRITE: every copy of the checkpoint's row-major bytes into a slot (the RAM block, the file staging
    // buffer, the slab: whole 16-row blocks) runs as a kernel that writes the lane encoding instead
    // of the memcpy (moefuse_copy_lanes*, Gpu::lane_slots), and the stage kernels of moerouter_stage_lanes.cpp gather and
    // encode in one pass. A slot is never row-major and nothing is launched after a write. The scale planes stay row-major (every reader
    // of them is unchanged); a slot to slot copy (a recycled transient slot) is a plain copy of lanes.
    void lane_register_slots(ExpertSlotCache& cache, const std::array<PackedOperand, 3>& operands, uint32_t experts) {
        if (!packed_dispatch_) throw std::logic_error("lane slots need the packed kernels");
        auto* fused = moe_fused_kernels();
        if (!fused) throw std::logic_error("lane slots need the fused expert kernels");
        const auto shape = lane_shape(*fused, experts, operands);
        if (shifter_lanes::signed_book(operands[0].bits) && !lane_single_book(operands))
            throw std::runtime_error("lane slots need one book for gate and up");
        for (size_t i = 0; i < 3; ++i) {
            const auto& plane = cache.planes.at(operands[i].weights);
            const auto book = shifter_lanes::signed_book(operands[i].bits)
                ? view(static_cast<size_t>(operands[i].book), moe_book_bytes(operands[i].bits)) : View{};
            device_.gpu->lane_slots(plane->handle, uint64_t(cache.quota) * operands[i].rows * shape.row_bytes[i],
                                              operands[i].bits, operands[i].columns, book.base ? book.base + book.offset : nullptr);
        }
        cache.operands = operands;
        cache.lanes = true;
    }

    double run_route(ExpertSlotCache& cache, const std::array<PackedOperand,3>& routed) {
        const auto* ids = static_cast<const unsigned*>(cache.directory_io->mapped) + 256;
        const unsigned rank = ids[9];
        if (rank > 8) throw std::runtime_error("invalid CPU expert rank");
        if (rank == 8) return 0;
        const auto start = std::chrono::steady_clock::now();
        shifter_native::experts::run_decode_worker(cache.epoch, 1, 1, {ids+rank, 1}, 1,
            static_cast<const float*>(cache.host_input->mapped), static_cast<float*>(cache.host_result->mapped), 2048,
            [&](const auto& request) { project_cpu_routes(routed, 256, request); });
        return std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-start).count();
    }

    void account_route(double ns) {
        if (ns > 0) {
            ++cpu_expert_routes_;
            cpu_expert_ns_ += ns;
        }
    }

    void enqueue_route(ExpertSlotCache& cache, std::array<PackedOperand,3> routed, uint64_t ticket) {
        auto task = std::make_shared<std::packaged_task<double()>>([this, &cache, routed, ticket] {
            device_.route_timeline->wait(ticket);
            const gpu::Point done{device_.route_timeline.get(), ticket + 1};
            double ns;
            try {
                ns = run_route(cache, routed);
            } catch (...) {
                // Unblock the queue, then fail the whole step at completion.
                device_.gpu->raise(done);
                throw;
            }
            device_.gpu->raise(done);
            return ns;
        });
        auto result = task->get_future();
        route_pool_->enqueue([task] { (*task)(); });
        route_tasks_.push_back(std::move(result));
        ++route_notifications_;
    }

    bool can_use_mailbox(const KernelSet& fused) const {
        return mailbox_enabled_ && !device_.capturing() &&
               fused.find("moe_rotate_wide_mailbox");
    }

    unsigned next_mailbox_ticket() const {
        return mailbox_done_.valid() ? mailbox_count_.load() + 1 : 1;
    }

    unsigned prepare_mailbox(const std::array<PackedOperand,3>& routed) {
        if (!mailbox_done_.valid()) {
            if (!mailbox_) mailbox_ = lasting_buffer(mailbox_bytes, true);
            auto* words = static_cast<uint32_t*>(mailbox_->mapped);
            words[4096] = words[4112] = words[4128] = 0;
            mailbox_stop_.store(false);
            mailbox_count_.store(0);
            if (!route_pool_) route_pool_ = std::make_unique<shifter_native::TaskPool>(
                shifter_native::TaskPoolOptions{1,40});
            // Poll one doorbell for the whole step. No per-layer task or
            // CPU acknowledgement when the router did not assign a miss.
            auto task = std::make_shared<std::packaged_task<std::pair<unsigned,double>()>>([this,words] {
                unsigned last = 0, count = 0;
                double elapsed = 0;
                while (!mailbox_stop_.load(std::memory_order_acquire)) {
                    unsigned id = std::atomic_ref<uint32_t>(words[4096]).load(std::memory_order_acquire);
                    if (id == last) {
                        Device::cpu_relax();
                        continue;
                    }
                    if (id < last || id > mailbox_count_.load(std::memory_order_acquire) || words[4097] >= 256)
                        throw std::runtime_error("invalid B70 expert doorbell");
                    const unsigned expert = words[4097];
                    const auto start = std::chrono::steady_clock::now();
                    auto* result = reinterpret_cast<float*>(words);
                    shifter_native::experts::run_decode_worker(id, 1, 1, {&expert, 1}, 1, result + 2048, result, 2048,
                        [&](const auto& request) { project_cpu_routes(mailbox_operands_[id-1], 256, request); });
                    std::atomic_ref<uint32_t>(words[4112]).store(id, std::memory_order_release);
                    elapsed += std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-start).count();
                    last = id;
                    ++count;
                }
                return std::pair{count,elapsed};
            });
            route_pool_->enqueue([task] { (*task)(); });
            mailbox_done_ = task->get_future();
        }
        const unsigned n = mailbox_count_.load();
        mailbox_operands_.at(n) = routed;
        mailbox_count_.store(n+1, std::memory_order_release);
        ++mailbox_candidates_;
        return n+1;
    }
    void drain_routes() {
        if (mailbox_done_.valid()) {
            device_.submit();
            mailbox_stop_.store(true);
            const auto [count,ns] = mailbox_done_.get();
            auto* words = static_cast<uint32_t*>(mailbox_->mapped);
            if (words[4128] || words[4096] != words[4112])
                throw std::runtime_error("B70 CPU expert reply timed out at ticket " + std::to_string(words[4128]) + " (doorbell " +
                                         std::to_string(words[4096]) + ", reply " + std::to_string(words[4112]) + ", tickets " +
                                         std::to_string(mailbox_count_.load()) + ", served " + std::to_string(count) + ")");
            mailbox_requests_ += count;
            route_notifications_ += count;
            cpu_expert_routes_ += count;
            cpu_expert_ns_ += ns;
        }
        std::exception_ptr failure;
        for (auto& task : route_tasks_) {
            try { account_route(task.get()); }
            catch (...) { failure = std::current_exception(); }
        }
        route_tasks_.clear();
        if (failure) std::rethrow_exception(failure);
    }

    static constexpr unsigned slot_directory_words = 276;    // slot of each expert [256], this visit's experts [8], unused, the CPU's rank, its quotas, unused, staging slots [8]

    void visit_fused_slots(ExpertSlotCache& c, size_t key) {
        if (!c.epoch) device_.submit(); // prefill routing samples
        device_.begin();
        prepare_slot_visit(c,key,256);
        ++c.epoch;
        if (!c.directory_io) c.directory_io=lasting_buffer(slot_directory_words*sizeof(unsigned),true);
        auto* table=static_cast<unsigned*>(c.directory_io->mapped);
        std::copy_n(c.forward.begin(),256,table);
        std::copy_n(c.staging.begin(), 8, table + 268);
        table[266] = mailbox_cpu_misses_;
        device_.order();
        slot_reports_.push_back({&c,true});
    }

    struct SlotReport {
        ExpertSlotCache* cache;
        bool gpu;
        std::array<unsigned, 8> keys{};
        std::array<int, 8> locations{};          // the slot that served each key, -1 for a host route
    };
    std::vector<SlotReport> slot_reports_;

    // The normal end of the step makes the selected IDs visible.
    // Process both host and device selections in layer order under one budget.
    void finish_slot_reports(std::vector<SlotReport>& completed) {
        for (auto& report : completed) {
            auto& c = *report.cache;
            if (report.gpu) {
                auto ids = static_cast<const unsigned*>(c.directory_io->mapped) + 256;
                for (unsigned i=0; i<8; ++i) {
                    auto key = report.keys[i] = ids[i];
                    if (key >= c.forward.size()) throw std::runtime_error("invalid GPU slot report");
                    int slot = c.forward[key];
                    if (slot >= 0) {
                        ++expert_gpu_hits_;
                        c.directory.last_used[slot] = c.epoch;
                    } else {
                        if (i == ids[9]) {
                            report.locations[i] = -1; // CPU input was never staged.
                            continue;
                        }
                        slot = c.stage(i, key);
                        for (const auto& [index, bank] : c.planes) {
                            auto bytes = binding_.at(index)[2] / c.forward.size();
                            expert_stage_bytes_ += bytes;
                            expert_cache_upload_bytes_ += bytes;
                        }
                    }
                    report.locations[i] = slot;
                }
            }
        }
        if (residency_.configured()) finish_residency(completed, false);
        if (device_.recording) {
            // Later consumers are ordered behind the transfer-to-compute
            // barrier on this queue. The host can return the scored token.
            device_.kick();
            residency_copy_pending_ = true;
        }
    }
    bool residency_copy_pending_ = false;

    void wait_for_residency_copies() {
        if (!residency_copy_pending_) return;
        device_.submit();
        residency_copy_pending_ = false;
    }
    struct PromptRoutes { ScratchPool::Lease ids; unsigned count; };
    std::map<size_t, PromptRoutes> prompt_routes_;
    unsigned expert_lanes_ = 8, prompt_tail_ = 512;
    uint64_t expert_generation_{};
    shifter_native::assignment::MissRule miss_rule_;   // which path serves a layer's misses (calibrated costs)
    uint64_t expert_recycled_bytes_{};
    unsigned transient_slots_{};
    uint64_t expert_stage_bytes_{};
    std::map<size_t, ExpertSlotCache> expert_slot_caches_;
    // The shared placement policy (recipes/shared/native/common/residency_policy.h). When configured it replaces the
    // per-layer promotion rule: capacities come from the global ranking, swaps publish a fixed number of steps later.
    shifter_native::residency::Driver residency_;
    std::map<size_t, std::vector<shifter_native::residency::Publication>> residency_fill_;
    std::vector<shifter_native::residency::Route> step_routes_;
    uint64_t residency_swaps_{}, residency_admissions_{}, residency_returns_{}, residency_hits_{}, residency_misses_{}, residency_vram_only_hits_{}, residency_exchanges_{};
    std::vector<shifter_native::residency::Publication> leaving_experts_;   // promoted over a VRAM-only victim, copy not recorded yet
    // Defaults until configure_expert_cache, which the memory planner calls.
    unsigned expert_cache_quota_ = 32;
    uint64_t expert_gpu_hits_{}, expert_cache_upload_bytes_{}, expert_cache_device_bytes_{};
    bool gpu_expert_misses_ = false;

    std::unique_ptr<KernelSet> index_dispatch_;


    uint64_t payload_bytes_{}, device_bytes_{}, staging_bytes_{};
    uint64_t host_weight_bytes_{};
    bool cpu_experts_enabled_ = false;
    uint64_t cpu_expert_routes_{};
    double cpu_expert_ns_{};
    std::vector<float> cpu_expert_silu_;
    shifter_native::experts::CpuExpertWorker cpu_worker_;
    mutable std::map<int64_t, std::vector<uint8_t>> cpu_auxiliary_;
    mutable std::map<std::pair<int64_t,int64_t>, shifter_native::expert_simd::Table> cpu_books_;
    std::vector<Extent> extents_;
    uint64_t checked_ranges_{};
    // Intel B70 only. Layout in uint32 words shared with moe_mailbox.
    // Each layer joins before the next request, so one coherent slot suffices.
    static constexpr size_t mailbox_bytes = 4144 * sizeof(uint32_t);
    bool mailbox_enabled_{};
    unsigned mailbox_cpu_misses_ = 0x1fe;   // eligible actual miss counts for the width-one join
    ScratchPool::Lease mailbox_;
    std::atomic<bool> mailbox_stop_{true};
    std::atomic<unsigned> mailbox_count_{};
    std::array<std::array<PackedOperand,3>, 40> mailbox_operands_{};
    std::future<std::pair<unsigned,double>> mailbox_done_;
    uint64_t mailbox_candidates_{}, mailbox_requests_{};
    bool async_routes_{true};
    uint64_t route_notifications_{};
    std::vector<std::future<double>> route_tasks_;
    // Destroy the worker before its cache, scratch and lookup tables.
    std::unique_ptr<shifter_native::TaskPool> route_pool_;

#include "expert_residency.inc"

#include "mtp.inc"
};

// Kernel microbenchmark hook (diagnostics only): runs one compute kernel repeatedly against
// device-local buffers and reports GPU time, so kernels can be tuned in isolation.

} // namespace shifter_sycl::engine

PYBIND11_MODULE(_sycl_intel, module) {
    using namespace shifter_sycl::engine;
    shifter_native::resize::bind(module);
    shifter_native::bind_host_budget(module);
    module.def("device_memory_room", &device_room, py::call_guard<py::gil_scoped_release>());
    using shifter_native::DraftPolicy;
    py::class_<DraftPolicy>(module, "DraftPolicy", py::module_local())
        .def(py::init([](double draft_ms, std::vector<double> rounds) { return DraftPolicy({draft_ms, std::move(rounds)}); }), py::arg("draft_ms"), py::arg("rounds"))
        .def("configure", &DraftPolicy::configure, py::arg("adaptive"), py::arg("costs"), py::arg("depth"))
        .def("open", &DraftPolicy::open)
        .def("step_done", &DraftPolicy::step_done, py::arg("step"), py::arg("settled") = true)
        .def("decide", [](DraftPolicy& policy, int step, int count, float confidence) {
            const auto choice = policy.decide(step, count, confidence);
            return std::pair(choice.keep, choice.more);
        }, py::arg("step"), py::arg("count"), py::arg("confidence"))
        .def("settle", &DraftPolicy::settle, py::arg("accepted"))
        .def_readwrite("last_width", &DraftPolicy::last_width)
        .def_readonly("draft_ms", &DraftPolicy::draft_ms)
        .def_readonly("round_ms", &DraftPolicy::round_ms);

    py::class_<shifter_native::HostBytes, std::shared_ptr<shifter_native::HostBytes>>(module, "HostBytes", py::module_local(), py::buffer_protocol())
        .def("__len__", &shifter_native::HostBytes::size)
        .def_buffer([](shifter_native::HostBytes& held) { return py::buffer_info(reinterpret_cast<unsigned char*>(held.data()), py::ssize_t(held.size()), true); });
    py::class_<QsaIndexState>(module, "QsaIndexState", py::module_local())
        .def("advance", &QsaIndexState::advance, py::call_guard<py::gil_scoped_release>())
        .def("advance_device", &QsaIndexState::advance_device, py::call_guard<py::gil_scoped_release>())
        .def("_prefill_stage", &QsaIndexState::prefill_stage, py::arg("rows"))
        .def("share_stage", &QsaIndexState::share_stage, py::arg("other"))
        .def("_advance_staged", &QsaIndexState::advance_staged, py::arg("first"), py::arg("count"),
             py::call_guard<py::gil_scoped_release>())
        .def("reset", &QsaIndexState::reset, py::call_guard<py::gil_scoped_release>())
        .def("_test_digests", &QsaIndexState::test_digests, py::call_guard<py::gil_scoped_release>())
        .def("set_frontier", &QsaIndexState::set_frontier, py::call_guard<py::gil_scoped_release>());
    py::class_<PleState>(module, "PleState", py::module_local())
        .def(py::init<const std::string&, uint32_t, uint32_t, uint32_t, uint32_t,
                      float, const std::vector<float>&, const std::array<std::vector<float>, 3>&>())
        .def("advance", &PleState::advance, py::call_guard<py::gil_scoped_release>())
        .def("advance_resident", &PleState::advance_resident, py::arg("residual"), py::arg("key"), py::arg("value"),
             py::arg("tokens"), py::arg("first_row") = 0u, py::arg("slot") = 0u, py::call_guard<py::gil_scoped_release>())
        .def("advance_resident_windows", &PleState::advance_resident_windows, py::arg("residual"), py::arg("key"),
             py::arg("value"), py::arg("window"), py::arg("slots"), py::call_guard<py::gil_scoped_release>())
        .def("advance_resident_slots", &PleState::advance_resident_slots, py::arg("residual"), py::arg("key"),
             py::arg("value"), py::arg("slots"), py::call_guard<py::gil_scoped_release>())
        .def("reset", &PleState::reset, py::call_guard<py::gil_scoped_release>())
        .def("rewind_recording", &PleState::rewind_recording, py::call_guard<py::gil_scoped_release>())
        .def("reset_slot", &PleState::reset_slot, py::arg("slot"), py::call_guard<py::gil_scoped_release>())
        .def("position", &PleState::position, py::arg("slot") = 0u, py::call_guard<py::gil_scoped_release>())
        .def("enable_snapshots", &PleState::enable_snapshots, py::call_guard<py::gil_scoped_release>())
        .def("arm_snapshots", &PleState::arm_snapshots)
        .def("allow_repeat", &PleState::allow_repeat)
        .def("in_place", &PleState::in_place)
        .def("settle_history", &PleState::settle_history, py::call_guard<py::gil_scoped_release>())
        .def("mark_pass", &PleState::mark_pass)
        .def("return_to_mark", &PleState::return_to_mark)
        .def("_test_digests", &PleState::test_digests, py::call_guard<py::gil_scoped_release>())
        .def("restore_snapshot", &PleState::restore_snapshot, py::arg("n"), py::arg("slot"), py::arg("position"),
             py::call_guard<py::gil_scoped_release>());
    py::class_<ProtectedAttentionState>(module, "ProtectedAttentionState", py::module_local())
        .def(py::init<const std::string&, uint32_t, uint32_t, uint32_t>())
        .def("advance", &ProtectedAttentionState::advance, py::arg("q"), py::arg("k"), py::arg("v"),
             py::arg("gate"), py::arg("shortlist") = std::vector<uint32_t>{},
             py::call_guard<py::gil_scoped_release>())
        .def("reset", &ProtectedAttentionState::reset, py::call_guard<py::gil_scoped_release>())
        .def("_prefill_cache", &ProtectedAttentionState::prefill_cache)
        .def("_adopt_prefill", &ProtectedAttentionState::adopt_prefill, py::arg("n"))
        .def("_test_digests", &ProtectedAttentionState::test_digests, py::arg("spare") = 0u, py::call_guard<py::gil_scoped_release>())
        .def("set_frontier", &ProtectedAttentionState::set_frontier, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("position", &ProtectedAttentionState::position);
    py::class_<GdnState>(module, "GdnState", py::module_local())
        .def(py::init<const std::string&, uint32_t, uint32_t, uint32_t, float, float>())
        .def("advance", &GdnState::advance, py::call_guard<py::gil_scoped_release>())
        .def("reset", &GdnState::reset, py::call_guard<py::gil_scoped_release>())
        .def("_prefill_buffers", &GdnState::prefill_buffers, py::arg("slot"))
        .def_property_readonly("sequence_bytes", &GdnState::sequence_bytes)
        .def("_adopt_prefill", &GdnState::adopt_prefill, py::arg("n"), py::arg("slot"))
        .def("rewind_recording", &GdnState::rewind_recording, py::call_guard<py::gil_scoped_release>())
        .def("reset_slot", &GdnState::reset_slot, py::call_guard<py::gil_scoped_release>())
        .def("slot_position", &GdnState::slot_position)
        .def("enable_snapshots", &GdnState::enable_snapshots, py::call_guard<py::gil_scoped_release>())
        .def("arm_snapshots", &GdnState::arm_snapshots)
        .def("allow_repeat", &GdnState::allow_repeat)
        .def("in_place", &GdnState::in_place)
        .def_property_readonly("repeatable", &GdnState::repeatable)
        .def_static("settle_histories", &GdnState::settle_histories, py::arg("states"), py::call_guard<py::gil_scoped_release>())
        .def("mark_pass", &GdnState::mark_pass)
        .def_static("arm_all", &GdnState::arm_all, py::arg("states"), py::arg("armed"))
        .def_static("mark_all", &GdnState::mark_all, py::arg("states"))
        .def("return_to_mark", &GdnState::return_to_mark)
        .def("_test_digests", &GdnState::test_digests, py::call_guard<py::gil_scoped_release>())
        .def("settle", &GdnState::settle, py::call_guard<py::gil_scoped_release>())
        .def("restore_snapshot", &GdnState::restore_snapshot, py::arg("n"), py::arg("slot"), py::arg("position"), py::arg("path") = 0,
             py::call_guard<py::gil_scoped_release>())
        .def_static("restore_snapshots", &GdnState::restore_snapshots, py::arg("states"), py::arg("n"), py::arg("slot"),
                    py::arg("position"), py::arg("path") = 0, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("position", &GdnState::position);
    py::class_<PackedOperand>(module, "PackedOperand", py::module_local())
        .def(py::init<size_t, size_t, int64_t, uint32_t, uint32_t, uint32_t, uint32_t, int64_t, int64_t>());
    py::class_<DeviceRows>(module, "DeviceRows", py::module_local()).def_readwrite("update_bf16_ok", &DeviceRows::update_bf16_ok)
        .def_property_readonly("nbytes", [](const DeviceRows& rows) -> uint64_t { return rows.buffer ? rows.buffer->capacity : 0; });
    py::class_<WeightStore::RopeAxes, std::shared_ptr<WeightStore::RopeAxes>>(module, "RopeAxes", py::module_local());
    py::class_<WeightStore::DraftHeadState>(module, "DraftHeadState", py::module_local()).def_property_readonly("bytes", &WeightStore::DraftHeadState::bytes);
    py::class_<WeightStore>(module, "WeightStore", py::module_local())
        .def(py::init<const std::string&, const std::vector<Extent>&, const std::string&, bool, const std::set<size_t>&, uint64_t,
                      const std::set<size_t>&, std::shared_ptr<shifter_native::SharedHostBudget>,
                      std::shared_ptr<shifter_native::SharedByteBudget>>(),
             py::arg("path"), py::arg("extents"), py::arg("device_uuid"), py::arg("verify") = false,
             py::arg("host_indices") = std::set<size_t>{},
             py::arg("budget_bytes") = 0,
             py::arg("unplaced") = std::set<size_t>{},
             py::arg("host_ledger") = nullptr, py::arg("device_ledger") = nullptr, py::call_guard<py::gil_scoped_release>())
        .def("statistics", &WeightStore::statistics)
        .def("enable_cpu_offload", &WeightStore::enable_cpu_offload, py::arg("experts"),
             py::arg("attention") = std::nullopt, py::call_guard<py::gil_scoped_release>())
        .def("prepare_cpu_expert_activations", &WeightStore::prepare_cpu_expert_activations,
             py::call_guard<py::gil_scoped_release>())
        .def("configure_expert_cache", &WeightStore::configure_expert_cache, py::arg("quota"),
             py::arg("selected_staging"), py::arg("qsa_pages") = 0, py::arg("transient") = 0)
        .def("configure_expert_residency", &WeightStore::configure_expert_residency, py::arg("keys"), py::arg("expert_bytes"),
             py::arg("experts"), py::arg("grant_bytes"), py::arg("max_slots"), py::arg("transient"), py::arg("lag"),
             py::arg("hysteresis"), py::arg("budget_bytes"), py::arg("heat_keep"),
             py::arg("seed_tokens"), py::arg("exchange") = false)
        .def("preload_expert_store", &WeightStore::preload_expert_store, py::call_guard<py::gil_scoped_release>())
        .def("configure_expert_store", &WeightStore::configure_expert_store, py::arg("keys"), py::arg("planes"), py::arg("experts"),
             py::arg("ram_bytes"), py::arg("read_threads") = 8, py::call_guard<py::gil_scoped_release>())
        .def("configure_expert_offloading", &WeightStore::configure_expert_offloading,
             py::arg("stage_us"), py::arg("cpu_us"), py::arg("cpu_lanes"), py::arg("overlap_us") = 0)
        .def("_import_prefill", &WeightStore::import_prefill, py::arg("gdn"), py::arg("ple"), py::arg("attention"), py::arg("bank"), py::arg("n"),
             py::arg("data"), py::arg("second"), py::arg("slot") = 0)
        .def("begin_export", &WeightStore::begin_export)
        .def("finish_export", &WeightStore::finish_export)
        .def("abort_export", &WeightStore::abort_export)
        .def("export_gdn", &WeightStore::export_gdn, py::arg("state"), py::arg("slot"))
        .def("export_ple", &WeightStore::export_ple, py::arg("state"), py::arg("slot"))
        .def("export_attention", &WeightStore::export_attention, py::arg("state"), py::arg("first"), py::arg("last"))
        .def("import_attention", &WeightStore::import_attention, py::arg("state"), py::arg("first"), py::arg("data"))
        .def("export_index", &WeightStore::export_index, py::arg("state"), py::arg("last"))
        .def("import_index", &WeightStore::import_index, py::arg("state"), py::arg("last"), py::arg("data"))
        .def("trim_scratch", &WeightStore::trim_scratch, py::call_guard<py::gil_scoped_release>())
        .def("submission_count", &WeightStore::submission_count)
        .def("prepare_partial_layer", &WeightStore::prepare_partial_layer, py::arg("routed"),
             py::call_guard<py::gil_scoped_release>())
        .def("extend_device_budget", &WeightStore::extend_device_budget, py::arg("bytes"))
        .def("resize_expert_cache", &WeightStore::resize_expert_cache, py::arg("bytes"), py::call_guard<py::gil_scoped_release>())
        .def("partial_layer_statistics", &WeightStore::partial_layer_statistics)
        .def("reset_expert_cache", &WeightStore::reset_expert_cache, py::arg("keep_prefill_slots") = false,
             py::call_guard<py::gil_scoped_release>())
        .def("configure_expert_team", &WeightStore::configure_expert_team)
        .def("bindings", &WeightStore::bindings)
        .def("slab_memory", &WeightStore::slab_memory)
        .def("export_expert_layer", &WeightStore::export_expert_layer)
        .def("enable_lane_store", &WeightStore::enable_lane_store, py::arg("enabled"))
        .def("convert_lane_layer", &WeightStore::convert_lane_layer, py::arg("experts"), py::arg("routed"),
             py::call_guard<py::gil_scoped_release>())
        .def("residency_summary", &WeightStore::residency_summary)
        .def("_decode_graph", &WeightStore::decode_graph)
        .def("_verify_graph", &WeightStore::verify_graph)
        .def("_draft_graph", &WeightStore::draft_graph)
        .def("_finish_graph", &WeightStore::finish_graph)
        .def("_graph_stats", &WeightStore::graph_stats)
        .def("_try_mlp", &WeightStore::try_mlp)
        .def("set_moe_rows", &WeightStore::set_moe_rows, py::arg("rows"))
        .def("create_ple", &WeightStore::create_ple, py::keep_alive<0, 1>(), py::call_guard<py::gil_scoped_release>())
        .def("create_attention", &WeightStore::create_attention, py::keep_alive<0, 1>(), py::call_guard<py::gil_scoped_release>())
        .def("create_attention_slots", &WeightStore::create_attention_slots,
             py::arg("heads"), py::arg("kv_heads"), py::arg("capacity"), py::arg("slots"),
             py::arg("host_cache") = false, py::call_guard<py::gil_scoped_release>())
        .def("create_qsa_index", &WeightStore::create_qsa_index, py::keep_alive<0, 1>(), py::call_guard<py::gil_scoped_release>())
        .def("create_gdn", &WeightStore::create_gdn, py::arg("qk_heads"), py::arg("value_heads"),
             py::arg("width"), py::arg("query_scale"), py::arg("epsilon"), py::arg("slots") = 1,
             py::keep_alive<0, 1>(), py::call_guard<py::gil_scoped_release>())
        .def("moe_paths", &WeightStore::moe_paths, py::call_guard<py::gil_scoped_release>())
        .def("kernel_runs", &WeightStore::kernel_runs)
        .def("kernel_passes", &WeightStore::kernel_passes)
        .def("begin_pass", &WeightStore::begin_pass)
        .def("set_repeatable_windows", &WeightStore::set_repeatable_windows, py::arg("on"))
        .def("chain_pause", &WeightStore::chain_pause, py::arg("on"), py::call_guard<py::gil_scoped_release>())
        .def("leave_batch", &WeightStore::leave_batch, py::call_guard<py::gil_scoped_release>())
        .def("_last_expert_masks", &WeightStore::last_expert_masks, py::arg("wide"))
        .def("chain_ran", &WeightStore::chain_ran, py::call_guard<py::gil_scoped_release>())
        .def("chain_begin", &WeightStore::chain_begin, py::arg("rows"), py::arg("form"), py::call_guard<py::gil_scoped_release>())
        .def("read_behind_passes", &WeightStore::read_behind_passes, py::arg("rows"), py::arg("offset"), py::arg("blocks"), py::arg("block_bytes"), py::call_guard<py::gil_scoped_release>())
        .def("chain_missed", &WeightStore::chain_missed, py::call_guard<py::gil_scoped_release>())
        .def("dense_paths", &WeightStore::dense_paths, py::call_guard<py::gil_scoped_release>())
        .def("hyperconnection_paths", &WeightStore::hyperconnection_paths, py::call_guard<py::gil_scoped_release>())
        .def("project", &WeightStore::project, py::arg("weights"), py::arg("scales"),
             py::arg("signs"), py::arg("input"), py::arg("columns"), py::arg("row_offset"), py::arg("rows"),
             py::arg("bits"), py::arg("book") = -1, py::arg("second_book") = -1,
             py::arg("row_map") = std::vector<uint32_t>{}, py::arg("resident_input") = nullptr,
             py::arg("resident_output") = nullptr, py::arg("output_stride") = 0, py::arg("output_offset") = 0,
             py::arg("resident_row_map") = nullptr, py::arg("row_map_extent") = 0, py::arg("row_map_offset") = 0, py::arg("region") = 0,
             py::call_guard<py::gil_scoped_release>())
        .def("begin_batch", &WeightStore::begin_batch, py::call_guard<py::gil_scoped_release>())
        .def("kick", &WeightStore::kick, py::call_guard<py::gil_scoped_release>())
        .def("end_batch", &WeightStore::end_batch, py::arg("abort") = false, py::call_guard<py::gil_scoped_release>())
        .def("qsa_advance_resident", &WeightStore::qsa_advance_resident, py::arg("state"), py::arg("rows"),
             py::arg("tokens"), py::arg("first_row") = 0u, py::call_guard<py::gil_scoped_release>())
        .def("qsa_advance_resident_slots", &WeightStore::qsa_advance_resident_slots, py::arg("states"), py::arg("rows"),
             py::arg("window") = 1, py::call_guard<py::gil_scoped_release>())
        .def("gdn_layer", &WeightStore::gdn_layer, py::arg("state"), py::arg("weights"),
             py::arg("row_maps"), py::arg("input"), py::arg("taps"), py::arg("control_gain"),
             py::arg("norm_gain"), py::arg("sigmoid_gate"), py::arg("epsilon"), py::arg("scan") = false,
             py::arg("slots") = std::vector<uint32_t>{}, py::arg("slot") = 0u,
             py::arg("resident_input") = nullptr, py::arg("resident_output") = nullptr,
             py::call_guard<py::gil_scoped_release>())
        .def("attention_layer_slots", &WeightStore::attention_layer_slots, py::arg("states"),
             py::arg("weights"), py::arg("q_gain"), py::arg("k_gain"), py::arg("rotary"), py::arg("theta"),
             py::arg("epsilon"), py::arg("indexes"), py::arg("resident_input"), py::arg("resident_output"),
             py::call_guard<py::gil_scoped_release>())
        .def("attention_layer", &WeightStore::attention_layer, py::arg("state"), py::arg("weights"),
             py::arg("input"), py::arg("q_gain"), py::arg("k_gain"), py::arg("rotary"), py::arg("theta"),
             py::arg("epsilon"), py::arg("index"), py::arg("resident_input") = nullptr,
             py::arg("resident_output") = nullptr, py::call_guard<py::gil_scoped_release>())
        .def("expert", &WeightStore::expert, py::call_guard<py::gil_scoped_release>())
        .def("moe_pack_bytes", &WeightStore::moe_pack_bytes, py::arg("expert_count"), py::arg("routed"), py::arg("shared"))
        .def("moe_decode", &WeightStore::moe_decode, py::arg("gate_weights"),
             py::arg("shared_gate_weights"), py::arg("expert_count"), py::arg("routed"), py::arg("shared"),
             py::arg("input"), py::arg("resident_input") = nullptr, py::arg("resident_output") = nullptr,
             py::arg("a8") = false, py::arg("prefetch") = std::nullopt, py::arg("offload_decode") = false,
             py::call_guard<py::gil_scoped_release>())
        .def("_native_begin", &WeightStore::native_begin, py::arg("rows"), py::arg("layers"), py::arg("engram_layer"),
             py::arg("sequences"), py::arg("repeatable"), py::arg("banks_off_card"))
        .def("_native_layer", &WeightStore::native_layer, py::arg("layer"))
        .def("_native_end", &WeightStore::native_end)
        .def("_capture_begin", &WeightStore::capture_begin, py::arg("count"), py::arg("temporaries"))
        .def("_capture_layer", &WeightStore::capture_layer, py::arg("layer"))
        .def("_capture_end", &WeightStore::capture_end, py::arg("replay"), py::call_guard<py::gil_scoped_release>())
        .def("cut", &WeightStore::cut, py::arg("launches"), py::arg("what") = 0)
        .def("create_rows", &WeightStore::create_rows, py::keep_alive<0, 1>(), py::call_guard<py::gil_scoped_release>())
        .def("fit_rows", &WeightStore::fit_rows)
        .def("_export_rows", &WeightStore::export_rows, py::arg("rows"))
        .def("create_rows_bf16", &WeightStore::create_rows_bf16, py::keep_alive<0, 1>(), py::call_guard<py::gil_scoped_release>())
        .def("convert_residual", &WeightStore::convert_residual, py::call_guard<py::gil_scoped_release>())
        .def("record_taps", &WeightStore::record_taps, py::call_guard<py::gil_scoped_release>())
        .def("set_window_tree", &WeightStore::set_window_tree)
        .def("set_group_trees", &WeightStore::set_group_trees)
        .def("keep_path", &WeightStore::keep_path, py::arg("attention"), py::arg("indexes"), py::arg("ring"), py::arg("taps"), py::arg("start"), py::arg("path"), py::arg("count"),
             py::call_guard<py::gil_scoped_release>())
        .def("write_bytes", &WeightStore::write_bytes, py::arg("rows"), py::arg("offset"), py::arg("values"),
             py::arg("deferred") = false, py::call_guard<py::gil_scoped_release>())
        .def("read_bytes", &WeightStore::read_bytes, py::arg("rows"), py::arg("offset"), py::arg("bytes"),
             py::call_guard<py::gil_scoped_release>())
        .def("create_host_rows", &WeightStore::create_host_rows, py::keep_alive<0, 1>(), py::call_guard<py::gil_scoped_release>())
        .def("read_host_rows", &WeightStore::read_host_rows, py::call_guard<py::gil_scoped_release>())
        .def("grown_tree", &WeightStore::grown_tree)
        .def("write_host_rows", &WeightStore::write_host_rows, py::arg("rows"), py::arg("offset"), py::arg("values"),
             py::call_guard<py::gil_scoped_release>())
        .def("d2_native_forms", &WeightStore::d2_native_forms)
        .def("d2_kernel", &WeightStore::d2_kernel, py::arg("name"), py::arg("entry"),
             py::call_guard<py::gil_scoped_release>())
        .def("create_draft_head", &WeightStore::create_draft_head, py::keep_alive<0, 1>(), py::call_guard<py::gil_scoped_release>())
        .def("fit_screened_head", &WeightStore::fit_screened_head, py::call_guard<py::gil_scoped_release>())
        .def_static("screened_head_bytes", &WeightStore::screened_head_bytes)
        .def_static("screens_head", &WeightStore::screens_head)
        .def("project_screened", &WeightStore::project_screened, py::call_guard<py::gil_scoped_release>())
        .def("screened_rows", &WeightStore::screened_rows, py::call_guard<py::gil_scoped_release>())
        .def("draft_head_context", &WeightStore::draft_head_context)
        .def("draft_head_pass", &WeightStore::draft_head_pass)
        .def("draft_head_run", &WeightStore::draft_head_run)
        .def("draft_head_best", &WeightStore::draft_head_best)
        .def("d2_run", &WeightStore::d2_run, py::arg("buffers"), py::arg("steps"), py::arg("set") = 0,
             py::call_guard<py::gil_scoped_release>())
        .def("bf16_residual_supported", [](const WeightStore& self, uint32_t tokens) {
            return self.supports_bf16_residual(tokens);
        })
        .def("configure_token_inputs", &WeightStore::configure_token_inputs, py::call_guard<py::gil_scoped_release>())
        .def("token_inputs", &WeightStore::token_inputs, py::arg("tokens"), py::arg("history"),
             py::arg("residual"), py::arg("ngrams"), py::arg("streams"), py::arg("verify") = false,
             py::call_guard<py::gil_scoped_release>())
        .def("warm_token_tables", &WeightStore::warm_token_tables, py::call_guard<py::gil_scoped_release>())
        .def("hold_token_tables", &WeightStore::hold_token_tables, py::call_guard<py::gil_scoped_release>())
        .def("prefetch_token_rows", &WeightStore::prefetch_token_rows, py::arg("tokens"), py::arg("history"),
             py::call_guard<py::gil_scoped_release>())
        .def("argmax_rows", &WeightStore::argmax_rows, py::call_guard<py::gil_scoped_release>())
        .def("argmax_shares", &WeightStore::argmax_shares, py::call_guard<py::gil_scoped_release>())
        .def("wide_decode", &WeightStore::wide_decode)
        .def("set_consistent_decode", &WeightStore::set_consistent_decode,
             py::arg("enabled"), py::arg("optimized_verifier") = false)
        .def("create_rope_axes", [](WeightStore& self, const py::array_t<int32_t, py::array::c_style>& positions) {
            const std::span<const int32_t> values(positions.data(), size_t(positions.size()));
            py::gil_scoped_release release;
            return self.create_rope_axes(values);
        }, py::keep_alive<0, 1>(), py::arg("positions").noconvert())
        .def("use_rope_axes", &WeightStore::use_rope_axes, py::arg("axes").none(true))
        .def("overlay_rows", [](WeightStore& self, DeviceRows& residual, uint32_t first,
                                const py::array_t<uint16_t, py::array::c_style>& rows, uint32_t streams) {
            const std::span<const uint16_t> values(rows.data(), size_t(rows.size()));
            py::gil_scoped_release release;
            self.overlay_rows(residual, first, values, streams);
        }, py::arg("residual"), py::arg("first"), py::arg("rows").noconvert(), py::arg("streams"))
        .def("token_inputs_rows", &WeightStore::token_inputs_rows, py::call_guard<py::gil_scoped_release>())
        .def("apply_pending", &WeightStore::apply_pending, py::call_guard<py::gil_scoped_release>())
        .def("mtp_rmsnorm", &WeightStore::mtp_rmsnorm, py::call_guard<py::gil_scoped_release>())
        .def("mtp_combine", &WeightStore::mtp_combine, py::call_guard<py::gil_scoped_release>())
        .def("copy_rows", &WeightStore::copy_rows, py::call_guard<py::gil_scoped_release>())
        .def("read_rows", &WeightStore::read_rows, py::call_guard<py::gil_scoped_release>())
        .def("token_inputs_deferred", &WeightStore::token_inputs_deferred)
        .def("fill_token_inputs", &WeightStore::fill_token_inputs)
        .def("defer_residual", &WeightStore::defer_residual)
        .def("fill_residual", &WeightStore::fill_residual)
        .def("seal", &WeightStore::seal)
        .def("submit_sealed", &WeightStore::submit_sealed, py::call_guard<py::gil_scoped_release>())
        .def("start_sealed", &WeightStore::start_sealed, py::call_guard<py::gil_scoped_release>())
        .def("wait_sealed", &WeightStore::wait_sealed, py::call_guard<py::gil_scoped_release>())
        .def("record_rows_read", &WeightStore::record_rows_read)
        .def("take_rows_read", &WeightStore::take_rows_read)
        .def("record_best", &WeightStore::record_best)
        .def("take_best", &WeightStore::take_best)
        .def("best_row", &WeightStore::best_row, py::call_guard<py::gil_scoped_release>())
        .def("discard_recorded", &WeightStore::discard_recorded)
        .def("write_rows", &WeightStore::write_rows, py::arg("rows"), py::arg("values"),
             py::call_guard<py::gil_scoped_release>())
        .def("hyperconnection", &WeightStore::hyperconnection, py::arg("gain"),
             py::arg("streams"), py::arg("epsilon"), py::arg("down"), py::arg("up"), py::arg("injection"),
             py::arg("residual"), py::arg("pending"), py::arg("previous_gates"), py::arg("resident") = nullptr, py::arg("resident_pending") = nullptr,
             py::arg("resident_old_gates") = nullptr, py::arg("resident_hidden") = nullptr, py::arg("resident_gates") = nullptr,
             py::call_guard<py::gil_scoped_release>());
    py::class_<shifter_native::RegionCharge, std::shared_ptr<shifter_native::RegionCharge>>(module, "RegionCharge", py::module_local())
        .def_property_readonly("bytes", &shifter_native::RegionCharge::bytes)
        .def("free", &shifter_native::RegionCharge::release);
    auto store = py::reinterpret_borrow<py::class_<WeightStore>>(module.attr("WeightStore"));
    store.def("region_room", &WeightStore::region_room, py::arg("name")).def("charge_region", &WeightStore::charge_region, py::arg("name"), py::arg("bytes"));
    shifter_native::bind_regions<WeightStore>(module, store);
}
