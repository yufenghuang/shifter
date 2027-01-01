#include "shifter/recipes/types/sycl/intel/engine/device.h"

#include "shifter/recipes/types/sycl/intel/expert_lanes.h"
#include "shifter/recipes/types/sycl/intel/kernel_table.h"

#include <cstdio>
#include <ranges>

namespace shifter_native {
RegionLedger::Id& current_region() noexcept { thread_local RegionLedger::Id id = 0; return id; }
}

namespace shifter_sycl::engine {
namespace {

std::string hex(const std::array<std::uint8_t, 16>& uuid) {
    std::string text;
    char digits[3];
    for (const auto byte : uuid) {
        std::snprintf(digits, sizeof(digits), "%02x", unsigned(byte));
        text += digits;
    }
    return text;
}

gpu::Card& card_of(const std::string& uuid) {
    for (const auto& card : gpu::cards())
        if (hex(card->uuid) == uuid) return *card;
    throw std::runtime_error("no Intel GPU has the UUID " + uuid);
}

std::string mib(uint64_t bytes) { return std::to_string(bytes >> 20) + " MiB"; }

double nanoseconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count();
}

}  // namespace

uint64_t device_room(const std::string& uuid) {
    const auto& card = card_of(uuid);
    const auto [budget, used] = gpu::device_budget(card);
    const auto limit = std::min(card.vram, budget);
    return limit > used ? limit - used : 0;
}

// ---- the copy lane --------------------------------------------------------------------------------------------------

void UploadLane::open(gpu::Gpu& gpu) {
    gpu_ = &gpu;
    for (auto& buffer : buffers_) buffer = std::make_unique<Recording>(gpu);
    uploads_ = std::make_unique<gpu::Timeline>();
    computes_ = std::make_unique<gpu::Timeline>();
}

void UploadLane::close() noexcept {
    for (auto& buffer : buffers_) buffer.reset();
    gpu_ = nullptr;
}

UploadLane::Points UploadLane::take() {
    const Points points{{uploads_.get(), wait_upload_}, {computes_.get(), signal_compute_}};
    wait_upload_ = signal_compute_ = 0;
    return points;
}

Recording* UploadLane::begin() {
    if (busy_[slot_]) done_[slot_].wait();
    busy_[slot_] = false;
    buffers_[slot_]->clear();
    return buffers_[slot_].get();
}

uint64_t UploadLane::submit(uint64_t after_compute) {
    const uint64_t value = ++upload_value_;
    gpu_->submit(gpu::Gpu::Lane::copies, buffers_[slot_].get(), &done_[slot_], {computes_.get(), after_compute}, {uploads_.get(), value});
    busy_[slot_] = true;
    slot_ = (slot_ + 1) % ring;
    ++submissions_;
    return value;
}

void UploadLane::drain() {
    for (uint32_t i = 0; i < ring; ++i)
        if (busy_[i]) {
            done_[i].wait();
            busy_[i] = false;
        }
}

// ---- the device -----------------------------------------------------------------------------------------------------

Device::Device() = default;

Device::~Device() {
    if (!gpu) return;
    try {
        gpu->wait_idle();
    } catch (const std::exception& error) { std::fprintf(stderr, "shifter: closing the Intel engine: %s\n", error.what()); }
    region_scratch.clear();
    attention_partials.reset();
    scratch.reset();
    replay.clear();
    upload.close();
}

void Device::open(const std::string& requested_uuid) {
    auto& card = card_of(requested_uuid);
    if (!card.matrix) throw std::runtime_error(card.name + " has no matrix units of 16 lanes: the attention and prefill kernels need them");
    gpu = std::make_shared<gpu::Gpu>(card);
    uuid = requested_uuid;
    for (auto& buffer : command_buffers) buffer = std::make_unique<Recording>(*gpu);
    commands = command_buffers[0].get();
    upload.open(*gpu);
}

void Device::begin() {
    if (recording && batching) return;
    recording = false;
    wait_for(slot);
    commands = command_buffers[slot].get();
    commands->clear();
    recording = true;
    parts_played = 0;
    batch_started = true;
}

void Device::submit_buffer(uint32_t index, gpu::Point wait, gpu::Point raise) {
    gpu->submit(gpu::Gpu::Lane::compute, command_buffers[index].get(), &done[index], wait, raise);
    ++queue_submissions;
    in_flight[index] = true;
}

void Device::kick(uint64_t publish) {
    if (capturing() || !recording) return;
    if (!sealed.empty() || unfilled) throw std::runtime_error("work recorded ahead cannot be submitted yet");
    if (join_after || publish) {
        submit_buffer(slot, {route_timeline.get(), join_after}, {route_timeline.get(), publish});
        join_after = 0;
    } else {
        const auto [wait, raise] = upload.take();
        submit_buffer(slot, wait, raise);
    }
    recording = false;
    slot = (slot + 1) % command_ring;
    first_kick();
}

void Device::first_kick() {                      // the weight prefetcher starts together with the first submission of a step
    if (!on_first_kick) return;
    auto launch = std::move(on_first_kick);
    on_first_kick = nullptr;
    launch();
}

// A decode step ends in a tiny readback (the argmax words). A blocking wait for the whole step costs an interrupt and the way out of a deep sleep state
// with cold caches and a slow clock (about 0.2 ms a step on the B70's machine), so the host spins on the words: one core is busy while a step runs.
void Device::wait_for_words() {
    const auto start = std::chrono::steady_clock::now();
    const auto words = poll_words;
    const auto count = poll_count;
    poll_words = nullptr;
    const auto pending = [&] {
        for (uint32_t i = 0; i < count; ++i)
            if (words[i] == 0xffffffffu) return true;
        return false;
    };
    while (pending() && nanoseconds_since(start) < 2e9) cpu_relax();
    if (pending()) return;                       // 2 s without a result: the blocking wait reports the failure
    gpu->host_waited(false);
    // the submission ends moments after its last store: spin briefly before the blocking wait
    const uint32_t submitted = (slot + command_ring - 1) % command_ring;
    const auto spin = std::chrono::steady_clock::now();
    while (in_flight[submitted] && !done[submitted].ready() && nanoseconds_since(spin) < 3e5) cpu_relax();
}

void Device::submit() {
    if (capturing()) throw std::runtime_error("unexpected submission during decoder capture");
    if (recording) {
        gpu->chain_last();                       // the host is about to read
        kick();
    }
    if (poll_words) wait_for_words();
    if (std::ranges::find(in_flight, true) != in_flight.end()) {
        const auto start = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < command_ring; ++i)
            if (in_flight[i]) done[i].wait();
        host_wait_ns += nanoseconds_since(start);
        ++host_wait_count;
        in_flight.fill(false);
        gpu->host_waited(true);
    }
    upload.drain();
    if (batch_started) finish_batch();
    if (!replay.empty()) retire_recordings();
    // What the open region holds (activation codes of projections that are recorded but not all launched yet) must outlive a flush in its middle:
    // otherwise the pool hands the buffers out again while the rest of the region still reads them. In a batch they end with end_region or end_batch;
    // outside one every submit ends its region.
    if (!batching) region_scratch.clear();
}

void Device::end_region() {
    if (!batching) return submit();
    region_scratch.clear();
    order();
}

void Device::finish_batch() {
    batch_started = false;
    release_held_scratch();
}

void Device::release_held_scratch() {
    if (scratch) scratch->release_held();
}

bool Device::begin_batch() {
    if (!scratch) scratch = std::make_unique<ScratchPool>();
    scratch->hold = true;
    batching = true;
    return true;
}

void Device::end_batch(bool abort) {
    on_first_kick = nullptr;                     // a walk armed for a step that never submitted must not start with a later one
    if (abort) {                                 // the next begin() discards the partial recording
        recording = false;
        unfilled = 0;
        sealed.clear();                          // never submitted
    } else if (!sealed.empty()) {
        throw std::logic_error("work recorded ahead must be submitted or discarded");
    }
    submit();
    region_scratch.clear();
    batching = false;
    if (scratch) scratch->hold = false;
}

// Work recorded into a recording that was already submitted is lost without an error. begin() must come first.
void Device::require_recording() const {
    if (recording) return;
    for (const auto& each : command_buffers)
        if (each.get() == commands) throw std::logic_error("work recorded into a submitted recording");
}

void Device::order() {
    require_recording();
    if (capturing()) {
        ++inventory.barriers;
        if (inventory.compact) {
            if (inventory.last_sync == inventory.dispatches) return;
            inventory.last_sync = inventory.dispatches;
        }
        ++inventory.emitted;
    }
    commands->order();
}

void Device::run_isolated(const std::function<void(Recording*)>& record) {
    Recording isolated(*gpu);
    record(&isolated);
    gpu::Done ended;
    gpu->submit(gpu::Gpu::Lane::compute, &isolated, &ended);
    ++queue_submissions;
    ended.wait();
}

void Device::copy_isolated(const std::byte* source, std::byte* destination, uint64_t size) {
    run_isolated([&](Recording* work) { work->copy(destination, source, size); });
}

void Device::copy(const std::byte* source, std::byte* destination, uint64_t source_offset, uint64_t destination_offset, uint64_t size) {
    begin();
    order();
    commands->copy(destination + destination_offset, source + source_offset, size);
    order();
    submit();
}

void Device::seal(bool last) {
    if (!batching || !recording) throw std::logic_error("only an open batch can record work ahead");
    if (sealed.size() + 2 > command_ring) throw std::logic_error("too much work recorded ahead");
    sealed.push_back({slot, last});
    recording = false;
    slot = (slot + 1) % command_ring;
}

void Device::split_commands() {
    if (sealed.empty() && !unfilled) kick();
    else if (recording) seal(false);
}

uint32_t Device::submit_sealed() {
    if (sealed.empty()) throw std::logic_error("no work was recorded ahead");
    SealedBuffer part{};
    do {
        if (sealed.empty()) throw std::logic_error("a part recorded ahead was not sealed");
        part = sealed.front();
        sealed.pop_front();
        const auto [wait, raise] = upload.take();
        submit_buffer(part.index, wait, raise);
    } while (!part.last);
    if (sealed.empty()) first_kick();            // the last part is the step the prefetcher was armed for
    return part.index;
}

void Device::wait_for(uint32_t index) {
    if (!in_flight[index]) return;
    const auto start = std::chrono::steady_clock::now();
    done[index].wait();
    host_wait_ns += nanoseconds_since(start);
    ++host_wait_count;
    in_flight[index] = false;
}

void Device::signal_compute(uint64_t value) {
    upload.schedule_compute(0, value);
    if (recording) {
        kick();
        if (!upload.compute_pending()) return;
    }
    const auto [wait, raise] = upload.take();
    gpu->submit(gpu::Gpu::Lane::compute, nullptr, nullptr, wait, raise);
    ++queue_submissions;
}

// A freed buffer's address may be given out again. Its recordings go after the last submission that used them has ended.
void Device::retire_recordings() {
    const auto current = buffer_epoch->load();
    if (current == replay_epoch) return;
    replay.clear();
    replay_epoch = current;
}

// ---- memory ---------------------------------------------------------------------------------------------------------

void Device::open_regions() {
    region_ledger = device_ledger ? device_ledger->regions : std::make_shared<shifter_native::RegionLedger>();
    const auto region = [&](const char* name, bool elastic = false, int order = 0) {
        return shifter_native::MemoryRegion(region_ledger, this, name, elastic, order);
    };
    regions = {region("weights"), region("sequence state"), region("experts", true, 1), region("history mirror", true), region("workspace"), region("idle scratch", true, -1)};
    regions.idle.on_release([this](size_t) { if (!capturing() && scratch && scratch->has_device_cache()) free_idle_scratch(*this); });
}

Buffer::Buffer(const Device& device, uint64_t bytes, Place place) : capacity(bytes), gpu_(device.gpu) {
    const bool host = place == Place::host;
    std::shared_ptr<shifter_native::SharedByteBudget> account = host ? device.host_budget : nullptr;
    if (account && !account->try_charge(bytes))
        throw std::runtime_error("an allocation would exceed the process host memory budget: " + mib(bytes) + " needed, " + mib(account->available()) + " free");
    if (!host) charge = shifter_native::RegionCharge(device.accounts(), device.region(), bytes);
    handle = gpu_->allocate(bytes, host);
    if (!handle) {
        if (account) account->release(bytes);
        throw std::runtime_error("the driver has no " + mib(bytes) + (host ? " of pinned system memory" : " of GPU memory") + " left");
    }
    allocated = bytes;
    if (host) mapped = handle;
    epoch_ = device.buffer_epoch;
    account_ = std::move(account);
}

Buffer::~Buffer() {
    ++*epoch_;
    gpu_->free(handle, allocated, mapped != nullptr);
    if (account_) account_->release(allocated);
}

std::unique_ptr<Buffer> storage_buffer(Device& device, uint64_t bytes, bool host) {
    if (bytes > max_operand) throw std::invalid_argument("a buffer exceeds the largest operand");
    if (!host) make_room(device, bytes);
    return std::make_unique<Buffer>(device, bytes, host ? Place::host : Place::card);
}

ScratchPool::Lease ScratchPool::acquire(const Device& device, uint64_t bytes, bool host, bool lasting) {
    auto& bucket = host ? host_ : device_local_;
    const auto found = bucket.lower_bound(bytes);
    if (!lasting && found != bucket.end() && found->first - bytes <= std::max<uint64_t>(4096, bytes / 2)) {
        auto buffer = std::move(found->second);
        bucket.erase(found);
        cached_bytes_ -= buffer->allocated;
        ++hits_;
        if (!host) buffer->charge.move_to(device.region());
        return Lease(buffer.release(), Recycle{this});
    }
    auto buffer = std::make_unique<Buffer>(device, std::min(aligned(bytes, 256), max_operand), host ? Place::host : Place::card);
    ++allocations_;
    return Lease(buffer.release(), Recycle{this});
}

uint64_t ScratchPool::device_bytes() const {
    uint64_t bytes = 0;
    for (const auto& [capacity, buffer] : device_local_) bytes += buffer->allocated;
    return bytes;
}

bool ScratchPool::device_misses(uint64_t bytes) const {
    const auto found = device_local_.lower_bound(bytes);
    return found == device_local_.end() || found->first - bytes > std::max<uint64_t>(4096, bytes / 2);
}

void ScratchPool::capture_idle(gpu::Gpu& gpu) const {
    for (const auto& [capacity, buffer] : device_local_) gpu.capture_temporary(buffer->handle, capacity);
}

void ScratchPool::drop_device_cache() noexcept {
    deferred_.clear();
    for (const auto& [capacity, buffer] : device_local_) cached_bytes_ -= buffer->allocated;
    device_local_.clear();
}

void ScratchPool::release_held() noexcept {
    auto items = std::move(held_);
    held_.clear();
    deferred_.clear();
    for (auto& item : items) cache(std::move(item), true);
}

void ScratchPool::release(std::unique_ptr<Buffer> buffer) noexcept {
    if (hold && buffer->mapped) held_.push_back(std::move(buffer));
    else cache(std::move(buffer), !hold);
}

// Large prefill chunks keep gigabytes of activations in flight. A buffer that does not fit the cache is freed at once only when no queued work can
// still use it.
void ScratchPool::cache(std::unique_ptr<Buffer> buffer, bool may_destroy) noexcept {
    constexpr uint64_t limit = uint64_t(3) << 30;
    if (buffer->allocated > limit - cached_bytes_) {
        if (!may_destroy) deferred_.push_back(std::move(buffer));
        return;
    }
    cached_bytes_ += buffer->allocated;
    if (!buffer->mapped) buffer->charge.move_to(idle);
    const auto capacity = buffer->capacity;
    (buffer->mapped ? host_ : device_local_).emplace(capacity, std::move(buffer));
}

void free_idle_scratch(Device& device) {
    const bool open = device.recording;
    auto bound = std::move(device.region_scratch);
    device.region_scratch.clear();
    device.submit();
    device.region_scratch = std::move(bound);
    if (!device.scratch) return;
    device.scratch->drop_device_cache();
    if (open) device.begin();
}

bool over_budget(const Device& device, uint64_t bytes) {
    const auto needed = aligned(bytes, 256);
    return needed > device.accounts().room(device.region());
}

void make_room(Device& device, uint64_t bytes) {
    if (!over_budget(device, bytes)) return;
    const auto accounts = device.accounts();
    // Idle scratch goes first (its region's order), then what else the program can do without: what the native prefill keeps between prompts.
    if (!shifter_native::make_room(accounts, device.region(), aligned(bytes, 256)) &&
        !device.capturing() && device.scratch && device.scratch->has_device_cache()) free_idle_scratch(device);
}

ScratchPool::Lease scratch_buffer(Device& device, uint64_t bytes, bool host, bool lasting) {
    if (!bytes || bytes > max_operand) throw std::invalid_argument("a scratch buffer exceeds the largest operand");
    if (device.capturing() && host) throw std::runtime_error("dynamic host buffer in decoder capture");
    if (!device.scratch) device.scratch = std::make_unique<ScratchPool>();
    device.scratch->idle = device.regions.idle.id();
    // A request no cached buffer serves must fit the budget: the program's caches give way when it does not, the idle buffers first,
    // after the queued work that may still read them has finished. Where the cache serves the request, nothing changes.
    if (!host && (lasting || device.scratch->device_misses(bytes))) make_room(device, bytes);
    return device.scratch->acquire(device, bytes, host, lasting);
}

ScratchView scratch_view(Device& device, uint64_t bytes, bool host) {
    auto buffer = scratch_buffer(device, bytes, host);
    const View view{buffer->handle, 0, bytes};
    return {std::move(buffer), view};
}

ScratchView upload_view(Device& device, std::span<const float> values) {
    auto result = scratch_view(device, values.size_bytes(), true);
    std::memcpy(result.buffer->mapped, values.data(), values.size_bytes());
    return result;
}

std::unique_ptr<Buffer> persistent_upload(Device& device, const void* data, size_t size) {
    const auto bytes = std::max<uint64_t>(aligned(size, 4), 4);
    make_room(device, bytes);
    auto target = std::make_unique<Buffer>(device, bytes, Place::card);
    const auto staging = storage_buffer(device, bytes, true);
    std::memset(staging->mapped, 0, bytes);
    std::memcpy(staging->mapped, data, size);
    device.copy_isolated(staging->handle, target->handle, bytes);        // called in the middle of regions: must not flush them
    return target;
}

void record_history_copy(Device& device, const std::byte* from, uint64_t from_at, std::byte* to, uint64_t to_at, uint64_t bytes) {
    device.order();
    device.commands->copy(to + to_at, from + from_at, bytes);
    device.order();
}

uint64_t digest_of(Device& device, const std::byte* buffer, uint64_t offset, uint64_t bytes) {
    if (!bytes) return 0;
    const auto staging = scratch_buffer(device, bytes, true);
    device.copy(buffer, staging->handle, offset, 0, bytes);
    const auto* words = static_cast<const uint32_t*>(staging->mapped);
    uint64_t sum = 0xcbf29ce484222325ull;
    for (uint64_t i = 0; i < bytes / 4; ++i) sum = (sum ^ words[i]) * 0x100000001b3ull;
    return sum;
}

// ---- kernels --------------------------------------------------------------------------------------------------------

KernelRef KernelSet::build(const std::string& name, const std::string& family, bool own) {
    if (own && !kernel_known(name)) throw std::runtime_error("no kernel is named " + name);
    return gpu::kernel(name, family, own);
}

void KernelSet::open_packed() {
    operand_slots(14);
    prepare = build("prepare_h512", "prepare_h512");
    project = build("project_packed", "project_packed");
    project_wave32 = build("project_wave32", "project_wave32");
    narrow_by_bits[8] = build("project_narrow_b8", "project_narrow_b8");
    gemm_i8 = build("portable_i8_gemm_m8_sg16", "project_i8_gemm");
    for (const char* name : {"prepare_dense_a8_rotated", "prepare_dense_a8_rotated_r2", "prepare_dense_a8_rotated_r4"}) build_extra(name, name);
    extra["project_dense_a8_gemm"] = build("project_dense_a8_gemm_m8_direct", "project_dense_a8_gemm");
    quantize_i8 = build("quantize_a8", "quantize_a8");
    prepare_i8 = build("prepare_h512_a8", "prepare_h512_a8");
    extra["moe_pack_gate"] = build("moe_pack_gate_plain", "moe_pack_a8");
    extra["moe_pack_down"] = build("moe_pack_down", "moe_pack_a8");
    for (const std::string name : {"gate_b14", "gate_b17", "up_b14", "up_b17", "down_b4"}) extra["moe_gemm_" + name] = build("sg16_moe_" + name, "moe_gemm");
    // the expert formats that exist only as lanes
    for (const auto format : shifter_lanes::formats) {
        const auto lane_only = [&](const std::string& kernel) {
            const auto name = kernel + std::to_string(format);
            extra["moe_gemm_" + name] = build("sg16_moe_" + name, "moe_gemm", false);
            // the same kernel by its own name, for a staged bank the caller has converted (no registered lane bank)
            extra["moe_gemm_" + name + "_lanes"] = build("sg16_moe_" + name + "_lanes", "moe_gemm", false);
        };
        if (format != 14 && format != 17) {
            lane_only("gate_b");
            lane_only("up_b");
        }
        if (format != 4 && format != 12) lane_only("down_b");
    }
    gemm_f16 = build("direct_f16_gemm_m8", "project_f16_gemm");
    gemm_bf16 = build("portable_bf16_gemm_m8", "project_bf16_gemm");
    for (const char* name : {"hc_up_mix_m8", "hc_up_mix_f16", "hc_activate_f16"}) build_extra(name, name);
    for (const char* name : {"gemv_matrix_m8_b6", "gemv_matrix_m8_b8"}) build_extra(name, "gemv_matrix_m8");
    for (const char* name : {"dense_xmx_b6", "dense_xmx_b8", "dense_xmx_b16"})
        if (kernel_known(name)) build_extra(name, "dense_xmx");
    for (const char* name : {"dense_xmx_b4", "dense_xmx_b5", "dense_xmx_b9", "expand_rows_b4", "expand_rows_b5", "expand_rows_b6"}) build_alias(name, "dense_xmx");
    swiglu = build("expert_swiglu", "expert_swiglu");
}

}  // namespace shifter_sycl::engine
