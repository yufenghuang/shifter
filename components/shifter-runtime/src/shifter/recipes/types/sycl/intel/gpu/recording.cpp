// Recorded work: nothing here touches a queue.
#include "work.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace shifter_sycl::gpu {

std::byte* HostArena::keep(const void* data, std::size_t size) {
    const std::size_t bytes = (size + 15) & ~std::size_t(15);
    if (chunks_.empty() || used_ + bytes > chunks_.back().second) {
        const std::size_t capacity = std::max<std::size_t>(bytes, 64 * 1024);
        auto* chunk = static_cast<std::byte*>(sycl::malloc_host(capacity, context_));
        if (!chunk) throw std::bad_alloc();
        chunks_.emplace_back(chunk, capacity);
        used_ = 0;
    }
    auto* out = chunks_.back().first + used_;
    std::memcpy(out, data, size);
    used_ += bytes;
    return out;
}

void HostArena::clear() {
    for (; chunks_.size() > 1; chunks_.pop_back()) sycl::free(chunks_.back().first, context_);
    used_ = 0;
}

Op& Recording::Work::add_launch(Op::Kind kind, KernelRef entry, const Operands& views, const void* values, std::uint32_t value_bytes) {
    if (!entry) throw std::logic_error("a launch without a kernel");
    const bool lanes = views[0].base && gpu.native().banks.holds(views[0].base + views[0].offset);
    if (lanes && !entry->lanes)      // the kernel for rows would read lanes as rows and give wrong results
        for (const char* reader : {"gate_up", "down_join", "moe_gemm", "sg16_moe", "moe_direct", "project_narrow", "project_tiled", "routed_"})
            if (entry->label.find(reader) != std::string::npos) throw std::runtime_error("kernel " + entry->label + " cannot read an expert bank in lanes");
    const Kernel chosen = lanes && entry->lanes ? entry->lanes : entry->kernel;
    if (!chosen) throw std::runtime_error("no SYCL kernel is registered as " + entry->label);
    auto& op = ops.emplace_back();
    op.kind = kind;
    op.entry = entry;
    op.kernel = chosen;
    op.layer = gpu.native().layer.load(std::memory_order_relaxed);
    const auto same = [](const View& a, const View& b) { return a.base == b.base && a.offset == b.offset && a.range == b.range; };
    if (operands.empty() || !std::equal(views.begin(), views.end(), operands.back().begin(), same)) operands.push_back(views);
    op.operands = std::uint32_t(operands.size() - 1);
    op.constants = std::uint32_t(constants.size());
    op.constant_bytes = value_bytes;
    const auto* bytes = static_cast<const std::byte*>(values);
    constants.insert(constants.end(), bytes, bytes + value_bytes);
    ++launches;
    return op;
}

Recording::Recording(Gpu& gpu) : work_(std::make_unique<Work>(gpu)) {}
Recording::~Recording() = default;
std::uint32_t Recording::launches() const { return work_->launches; }

void Recording::clear() {
    auto& work = *work_;
    work.ops.clear();
    work.operands.clear();
    work.constants.clear();
    work.kept.clear();
    work.launches = 0;
    work.played = 0;
    work.graph.reset();
    work.no_graph = false;
}

void Recording::launch(KernelRef kernel, const Operands& operands, const void* constants, std::uint32_t constant_bytes, Groups groups) {
    if (groups.x && groups.y && groups.z) work_->add_launch(Op::Kind::launch, kernel, operands, constants, constant_bytes).groups = groups;
}

void Recording::launch_counted(KernelRef kernel, const Operands& operands, const void* constants, std::uint32_t constant_bytes, const std::byte* counts) {
    auto& op = work_->add_launch(Op::Kind::counted, kernel, operands, constants, constant_bytes);
    op.groups = {0, 0, 0};
    op.from = counts;
}

void Recording::copy(std::byte* to, const std::byte* from, std::uint64_t bytes) {
    if (!bytes) return;
    auto& op = work_->ops.emplace_back();
    op.kind = Op::Kind::copy;
    op.to = to, op.from = from, op.bytes = bytes;
}
void Recording::copy(std::byte* to, const std::byte* from, const Region* regions, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) copy(to + regions[i].to, from + regions[i].from, regions[i].bytes);
}

void Recording::fill(std::byte* to, std::uint64_t bytes, std::uint32_t word) {
    bytes &= ~std::uint64_t(3);
    if (!bytes) return;
    auto& op = work_->ops.emplace_back();
    op.kind = Op::Kind::fill;
    op.to = to, op.bytes = bytes, op.word = word;
}

void Recording::write(std::byte* to, const void* data, std::uint64_t bytes) {
    if (!bytes) return;
    auto& op = work_->ops.emplace_back();
    op.kind = Op::Kind::write;
    op.to = to, op.from = work_->kept.keep(data, bytes), op.bytes = bytes;
}

void Recording::order() {
    auto& ops = work_->ops;
    if (!ops.empty() && ops.back().kind != Op::Kind::order) ops.emplace_back().kind = Op::Kind::order;
}

void Recording::play(Recording& part) {
    auto& op = work_->ops.emplace_back();
    op.kind = Op::Kind::play;
    op.part = part.work_.get();
}

}  // namespace shifter_sycl::gpu
