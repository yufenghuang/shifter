// Records a pass for the planner of the chain and for the check that a list of launches is complete: run again, it must give every byte.
#include "shifter/native/host/sycl_overrides.h"
#include "work.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>

namespace shifter_sycl::gpu {
namespace {

long number_of(const shifter::host::SyclDiagnostics::Value& setting, long otherwise) {
    const char* value = setting.get();
    return value && *value ? std::strtol(value, nullptr, 10) : otherwise;
}

void add_range(CapturedOp& op, const void* p, std::uint64_t bytes, bool write) {
    const auto begin = reinterpret_cast<std::uintptr_t>(p);
    if (p && bytes) op.ranges.push_back({begin, begin + std::uintptr_t(bytes), write});
}

// the launches of the present engine, in its order, on its in-order queue
void replay_op(sycl::queue& queue, const CapturedOp& op) {
    switch (op.kind) {
    case CapturedOp::Kind::launch:
        if (op.pair) op.pair(queue, op.dispatches[0], op.dispatches[1]);
        else if (op.multi) op.multi(queue, op.dispatches.data(), op.dispatches.size());
        else op.kernels[0](queue, op.dispatches[0]);
        break;
    case CapturedOp::Kind::copy: queue.memcpy(op.destination, op.source, op.bytes); break;
    case CapturedOp::Kind::fill: queue.fill(static_cast<uint32_t*>(op.destination), op.word, op.bytes / 4); break;
    default: break;
    }
}
void replay_in_order(sycl::queue& queue, const CapturedPass& pass) {
    for (const auto& op : pass.ops) replay_op(queue, op);
    queue.wait_and_throw();
}

// SHIFTER_SYCL_CAPTURE_DUMP=prefix: the list as text, prefix.rows<N>.txt, one op a line. An address is the binding's buffer (its base
// names the allocation) plus offset; r / w (may write) / ? (access not known: held as read and write).
std::string dump_pass(const CapturedPass& pass) {
    const char* prefix = shifter::host::sycl_diagnostics.capture_dump.get();
    if (!prefix || !*prefix) return "";
    const std::string path = std::string(prefix) + ".rows" + std::to_string(pass.rows) + ".txt";
    std::FILE* out = std::fopen(path.c_str(), "w");
    if (!out) return "\ndump: cannot write " + path;
    static const char* const kinds[] = {"launch", "copy", "fill", "barrier", "other"};
    std::fprintf(out, "# index kind launch layer label | a launch: complete=0/1 (reason), ranges; per dispatch: groups, push bytes in hex, bindings i=base+offset:bytes\n");
    size_t launch = 0;
    for (size_t i = 0; i < pass.ops.size(); ++i) {
        const auto& op = pass.ops[i];
        const bool is = op.kind == CapturedOp::Kind::launch;
        std::fprintf(out, "%zu %s %zd %d %s", i, kinds[int(op.kind)], is ? ssize_t(launch++) : ssize_t(-1), op.layer, op.label.empty() ? "-" : op.label.c_str());
        if (is) std::fprintf(out, " | complete=%d%s%s%s", int(op.complete), op.reason.empty() ? "" : " (", op.reason.c_str(), op.reason.empty() ? "" : ")");
        if (op.kind == CapturedOp::Kind::copy || op.kind == CapturedOp::Kind::fill)
            std::fprintf(out, " | %p<-%p bytes=%zu word=%u", op.destination, op.source, op.bytes, op.word);
        std::fprintf(out, " | ranges");
        for (const auto& r : op.ranges)
            std::fprintf(out, " %s:%#llx+%llu", !op.complete && r.write ? "?" : r.write ? "w" : "r", (unsigned long long)r.begin, (unsigned long long)(r.end - r.begin));
        for (size_t k = 0; k < op.dispatches.size(); ++k) {
            const auto& d = op.dispatches[k];
            std::fprintf(out, " | d%zu groups=%u,%u,%u%s push=", k, d.groups.x, d.groups.y, d.groups.z, d.indirect ? ",indirect" : "");
            for (uint32_t b = 0; b < d.push_bytes; ++b) std::fprintf(out, "%02x", unsigned(static_cast<const uint8_t*>(d.push)[b]));
            std::fprintf(out, " bind");
            for (int b = 0; b < 12; ++b)
                if (const auto& v = d.bindings[b]; v.base)
                    std::fprintf(out, " %d=%#llx+%llu:%llu", b, (unsigned long long)reinterpret_cast<uintptr_t>(v.base), (unsigned long long)v.offset, (unsigned long long)v.range);
        }
        std::fprintf(out, "\n");
    }
    std::fclose(out);
    return "\ndump: " + path;
}

}  // namespace

void PassRecorder::zero_temporaries() {
    for (const auto& [begin, end] : temporaries) queue_->memset(reinterpret_cast<void*>(begin), 0, end - begin);
}

void PassRecorder::start(sycl::queue& queue) {
    if (!checked_ || queue_) return;
    queue_ = &queue;
    zero_temporaries();
}

void PassRecorder::before(sycl::queue& queue, const Dispatch* dispatches, const Kernel* kernels, std::size_t count) {
    if (checked_ && CaptureCheck::wanted()) check_.before(queue, dispatches, kernels, count);
}

void PassRecorder::launch(const Op* const* ops, const Dispatch* dispatches, std::size_t count, std::uint32_t touched, Kernel kernel, FusedPair pair,
                          MultiKernel multi) {
    CapturedOp out;
    out.pair = pair;
    out.multi = multi;
    out.complete = true;
    out.layer = ops[0]->layer;
    std::uint32_t declared = 0;
    for (std::size_t k = 0; k < count; ++k) declared |= ops[k]->entry->bindings.declared;
    for (std::size_t k = 0; k < count; ++k) {
        const auto& entry = *ops[k]->entry;
        const auto& bindings = entry.bindings;
        auto& views = pass.views.emplace_back();
        std::copy_n(dispatches[k].bindings, 12, views.begin());
        auto dispatch = dispatches[k];
        dispatch.bindings = views.data();
        dispatch.push = dispatch.push_bytes ? pass.keep(dispatches[k].push, dispatches[k].push_bytes) : nullptr;
        out.kernels.push_back(pair || multi ? ops[k]->kernel : kernel);
        out.dispatches.push_back(dispatch);
        out.label += (k ? "+" : "") + entry.label;
        const std::uint32_t reads = bindings.known ? bindings.declared | (touched & (bindings.declared | ~declared)) : touched;
        const std::uint32_t writes = bindings.known ? bindings.writable | (touched & ~declared) : touched;
        out.bound.emplace_back(reads | writes, writes);
        for (int i = 0; i < 12; ++i)
            if (reads >> i & 1 && views[i].base) add_range(out, views[i].base + views[i].offset, views[i].range, writes >> i & 1);
        if (dispatch.indirect) add_range(out, dispatch.indirect, 12, false);
        const char* why = !bindings.known ? "operands not in the table" : bindings.addresses ? "device addresses" : dispatch.indirect ? "counts on the card"
                          : entry.lanes && ops[k]->kernel == entry.lanes ? "lane kernel" : nullptr;
        if (why) {
            out.complete = false;
            if (out.reason.find(why) == std::string::npos) out.reason += (out.reason.empty() ? "" : ", ") + std::string(why);
        }
    }
    declare(out);                                                   // a declaration replaces what the table does not know
    if (queue_) check_.after(*queue_, out);
    pass.ops.push_back(std::move(out));
    // the router's record, behind it on the in-order queue and before the next layer overwrites it (RouterRecord)
    for (std::size_t k = 0; k < count && queue_; ++k) {
        const auto& name = ops[k]->entry->label;
        const bool router = name.find("moe_router_matrix") != std::string::npos ||
                            (name.find("moefuse_router") != std::string::npos && name.find("router_pack") == std::string::npos);
        const auto& scratch = dispatches[k].bindings[7];
        if (!router || !scratch.base || scratch.range < sizeof(RouterRecord::words)) continue;
        auto& record = pass.routers.emplace_back();
        record.layer = int(pass.routers.size()) - 1;
        record.op = pass.ops.size() - 1;
        record.scratch = scratch.base + scratch.offset;
        queue_->memcpy(record.words.data(), record.scratch, sizeof(record.words));
    }
}

void PassRecorder::transfer(CapturedOp::Kind kind, void* to, const void* from, std::uint64_t bytes, std::uint32_t word, const char* label) {
    CapturedOp out;
    out.kind = kind;
    out.destination = to;
    out.source = from;
    out.bytes = bytes;
    out.word = word;
    out.label = label;
    out.complete = true;
    check_.dirty();
    add_range(out, from, bytes, false);
    add_range(out, to, bytes, true);
    pass.ops.push_back(std::move(out));
}
void PassRecorder::other(const char* what) {
    CapturedOp out;
    out.kind = CapturedOp::Kind::other;
    out.label = what;
    pass.ops.push_back(std::move(out));
}
void PassRecorder::order() {
    CapturedOp out;
    out.kind = CapturedOp::Kind::barrier;
    out.complete = true;
    pass.ops.push_back(std::move(out));
}

std::string PassRecorder::finish(bool replay) {
    try {
        if (queue_) queue_->wait_and_throw();                       // the router records are copied into the pass
        std::string report = replay ? replay_and_compare() : std::string();
        if (CaptureCheck::wanted()) report += "\n" + check_.report();
        return report;
    } catch (const std::exception& error) {
        return std::string("replay failed: ") + error.what();
    }
}

// Run the captured list again and compare what it wrote with what the pass wrote. The card's bytes are left as the pass left them.
std::string PassRecorder::replay_and_compare() {
    size_t launches = 0, copies = 0, fills = 0, others = 0, incomplete = 0, last = SIZE_MAX;
    std::string what;
    std::map<std::string, size_t> unknown;
    for (size_t i = 0; i < pass.ops.size(); ++i) {
        const auto& op = pass.ops[i];
        const bool is = op.kind == CapturedOp::Kind::launch;
        launches += is;
        copies += op.kind == CapturedOp::Kind::copy;
        fills += op.kind == CapturedOp::Kind::fill;
        if (op.kind == CapturedOp::Kind::other) { ++others; what += " " + op.label; }
        if (is) last = i;
        if (is && !op.complete) { ++incomplete; ++unknown[op.label + " : " + op.reason]; }
    }
    char line[512];
    std::snprintf(line, sizeof(line), "rows %d: %zu ops, %zu launches, %zu copies, %zu fills, %zu other, %zu with unknown accesses, %llu ops of the copy lane left out",
                  pass.rows, pass.ops.size(), launches, copies, fills, others, incomplete, (unsigned long long)copy_lane_ops.load());
    std::string report = line + (", " + std::to_string(pass.routers.size()) + " router records");
    report += dump_pass(pass);
    for (const auto& [name, count] : unknown) report += "\nunknown " + std::to_string(count) + " x " + name;
    if (!queue_ || last == SIZE_MAX) return report + "\nnot replayed: nothing to replay";
    if (others) return report + "\nnot replayed:" + what;
    auto& queue = *queue_;
    queue.wait_and_throw();
    std::vector<std::pair<uintptr_t, uintptr_t>> written;
    for (const auto& op : pass.ops)
        for (const auto& range : op.ranges) {
            // preflight: both ends lie in an allocation of this context (the payload of an inline update is the pass's own)
            if (op.label != "update" || range.write)
                for (const auto end : {range.begin, range.end - 1})
                    if (sycl::get_pointer_type(reinterpret_cast<const void*>(end), queue.get_context()) == sycl::usm::alloc::unknown)
                        return report + "\nnot replayed: a range of " + op.label + " is outside the allocations";
            if (range.write) written.emplace_back(range.begin, range.end);
        }
    std::sort(written.begin(), written.end());
    size_t merged = 0;
    for (const auto& r : written) {
        if (merged && r.first <= written[merged - 1].second) written[merged - 1].second = std::max(written[merged - 1].second, r.second);
        else written[merged++] = r;
    }
    written.resize(merged);
    uint64_t total = 0, zeroed = 0;
    for (const auto& r : written) total += r.second - r.first;
    if (total > uint64_t(number_of(shifter::host::sycl_diagnostics.capture_mib, 4096)) << 20)      // two copies of it are kept in host memory
        return report + "\nnot replayed: the written ranges are " + std::to_string(total >> 20) + " MB";
    // the written bytes that lie in temporaries: zero again before every replay
    std::vector<std::pair<uintptr_t, uintptr_t>> wipe;
    for (const auto& w : written)
        for (const auto& t : temporaries) {
            const auto begin = std::max(w.first, t.first), end = std::min(w.second, t.second);
            if (begin < end) { wipe.emplace_back(begin, end); zeroed += end - begin; }
        }
    const auto read = [&] {
        std::vector<std::vector<uint8_t>> bytes;
        bytes.reserve(written.size());
        for (const auto& r : written) {
            bytes.emplace_back(r.second - r.first);
            queue.memcpy(bytes.back().data(), reinterpret_cast<const void*>(r.first), bytes.back().size());
        }
        queue.wait_and_throw();
        return bytes;
    };
    const auto first = read();
    const auto registered = replayer();
    std::snprintf(line, sizeof(line), "\nreplay through %s: %zu written ranges, %llu bytes, %llu of them in temporaries",
                  registered ? "the native core" : "the engine's queue, in order", written.size(), (unsigned long long)total, (unsigned long long)zeroed);
    report += line;
    // one run of the list without op `drop` (SIZE_MAX: all of it): empty when every written byte came out as in the pass
    const auto compare = [&](size_t drop) {
        for (const auto& [begin, end] : wipe) queue.memset(reinterpret_cast<void*>(begin), 0, end - begin);
        // the last launch's outputs (the head's result, in host memory) are spoiled too
        for (const auto& range : pass.ops[last].ranges)
            if (range.write) queue.memset(reinterpret_cast<void*>(range.begin), 0xAB, range.end - range.begin);
        queue.wait_and_throw();
        CapturedPass list = pass;          // its dispatches point into `pass`, which stays
        if (drop != SIZE_MAX) list.ops.erase(list.ops.begin() + drop);
        const auto t0 = std::chrono::steady_clock::now();
        (registered ? registered : replay_in_order)(queue, list);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const auto second = read();
        size_t differing = 0;
        std::string where;
        for (size_t k = 0; k < written.size(); ++k) {
            if (first[k] == second[k]) continue;
            const auto at = size_t(std::mismatch(first[k].begin(), first[k].end(), second[k].begin()).first - first[k].begin());
            if (!differing++) {
                const uintptr_t address = written[k].first + at;
                for (const auto& op : pass.ops)
                    for (const auto& range : op.ranges)
                        if (range.write && range.begin <= address && address < range.end) where = op.label;
            }
            queue.memcpy(reinterpret_cast<void*>(written[k].first), first[k].data(), first[k].size());
        }
        queue.wait_and_throw();
        char result[256];
        std::snprintf(result, sizeof(result), "%.2f ms wall, %s (%zu ranges differ)", ms, differing ? "DIFFERENT" : "SAME", differing);
        return std::string(result) + (differing ? ", first last written by " + where : "");
    };
    report += "\nreplay full: " + compare(SIZE_MAX);
    // the control: SHIFTER_SYCL_CAPTURE_DROP=a,b,... each a launch number or a part of a label; one replay without each
    const char* list = shifter::host::sycl_diagnostics.capture_drop.get();
    std::string tokens = list ? list : "";
    bool dropped = false;
    for (size_t at = 0; at < tokens.size();) {
        const size_t comma = std::min(tokens.find(',', at), tokens.size());
        const std::string token = tokens.substr(at, comma - at);
        at = comma + 1;
        if (token.empty()) continue;
        const bool number = token.find_first_not_of("0123456789") == std::string::npos;
        size_t chosen = SIZE_MAX, launch = 0, at_launch = 0;
        for (size_t i = 0; i < pass.ops.size() && chosen == SIZE_MAX; ++i) {
            if (pass.ops[i].kind != CapturedOp::Kind::launch) continue;
            if (number ? launch == std::stoul(token) : pass.ops[i].label.find(token) != std::string::npos) { chosen = i; at_launch = launch; }
            ++launch;
        }
        if (chosen == SIZE_MAX) { report += "\ndrop " + token + ": no such launch"; continue; }
        const auto& op = pass.ops[chosen];
        // what these write is used as an index by a later launch: a replay without them is not run
        bool index = false;
        for (const char* word : {"router", "top8", "make_jobs", "group_routes", "moe_pack", "Qsa", "qsa", "Delta", "probe"})
            index |= op.label.find(word) != std::string::npos;
        if (index) { report += "\ndrop " + token + ": refused, " + op.label + " writes indices"; continue; }
        std::string outputs;
        for (const auto& r : op.ranges)
            if (r.write) {
                std::snprintf(line, sizeof(line), " %#llx+%llu", (unsigned long long)r.begin, (unsigned long long)(r.end - r.begin));
                outputs += line;
            }
        report += "\ndrop launch " + std::to_string(at_launch) + " " + op.label + " (writes" + outputs + "): " + compare(chosen);
        dropped = true;
    }
    if (dropped) report += "\nreplay full again: " + compare(SIZE_MAX);
    if (CaptureCheck::reads_wanted()) {
        for (const auto& [begin, end] : wipe) queue.memset(reinterpret_cast<void*>(begin), 0, end - begin);      // as every replay begins
        queue.wait_and_throw();
        report += CaptureCheck::check_reads(queue, pass, replay_op);
        report += "\nreplay after the read check: " + compare(SIZE_MAX);
    }
    return report;
}

void Gpu::capture_begin(int rows) {
    const std::lock_guard lock(native_->compute.mutex);
    native_->layer = -1;
    native_->capture = std::make_unique<PassRecorder>(rows, true);
}
void Gpu::capture_temporary(std::byte* at, std::uint64_t bytes) {
    if (!native_->capture || !at || !bytes) return;
    const auto begin = reinterpret_cast<std::uintptr_t>(at);
    native_->capture->temporaries.emplace_back(begin, begin + std::uintptr_t(bytes));
}
void Gpu::capture_layer(int layer) { native_->layer = std::int16_t(layer); }
std::string Gpu::capture_end(bool replay) {
    const std::lock_guard lock(native_->compute.mutex);
    native_->layer = -1;
    const auto recorder = std::move(native_->capture);
    return recorder ? recorder->finish(replay) : std::string();
}

}  // namespace shifter_sycl::gpu
