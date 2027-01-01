#pragma once
// SHIFTER_SYCL_CAPTURE_CHECK=1: while a pass is captured, the declared writes of every launch are held against the bytes that really
// changed (kernel.h: KernelAccess). In front of a launch the queue is drained and every watched byte is hashed in blocks of 64 bytes,
// behind it again: a changed block that no declared write touches is an error of the declaration. Watched: the views bound so far in
// the pass, less what a declaration calls weights; a view above the cap (SHIFTER_SYCL_CAPTURE_CHECK_MIB, 256) is left out and said.
// A launch that writes the bytes that were already there is not seen. The pass runs with a wait at every launch: for checking only.
#include "shifter/native/host/sycl_overrides.h"
#include "captured_pass.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace shifter_sycl {

class CaptureCheck {
public:
    static bool wanted() {
        static const bool on = [] {
            const char* s = shifter::host::sycl_diagnostics.capture_check.get();
            return s && *s && *s != '0';
        }();
        return on;
    }

    void reset() {
        views_.clear();
        weights_.clear();
        watched_.clear();
        checked_ = undeclared_ = errors_ = 0;
        left_.clear();
        layout_of_after_.clear();
        armed_ = false;
    }
    // something else wrote (a copy, a fill): what was hashed behind the last launch no longer stands
    void dirty() { layout_of_after_.clear(); }

    // in front of the launch of ds[0..n) with kernels ks
    void before(sycl::queue& q, const Dispatch* ds, const Kernel* ks, std::size_t n) {
        const std::uint64_t cap = cap_bytes();
        for (std::size_t i = 0; i < n; ++i) {
            KernelAccess one;
            if (!ds[i].indirect && access_of(ks[i], ds[i], one))
                for (const auto& r : one.ranges)
                    if (r.kind != native::Kind::state && r.at && r.bytes) add(weights_, r.at, r.bytes);
            for (int b = 0; b < 12; ++b) {
                const View& v = ds[i].bindings[b];
                if (!v.base || !v.range) continue;
                const std::byte* at = v.base + v.offset;
                if (v.range > cap) { add(left_, at, v.range); continue; }
                // preflight of the hash: both ends lie in an allocation of this context
                if (sycl::get_pointer_type(at, q.get_context()) == sycl::usm::alloc::unknown ||
                    sycl::get_pointer_type(at + v.range - 1, q.get_context()) == sycl::usm::alloc::unknown) continue;
                add(views_, at, v.range);
            }
        }
        lay_out();
        q.wait_and_throw();
        // behind the launch in front nothing else ran: its second hash is this one's first
        if (!layout_of_after_.empty() && layout_of_after_ == watched_) before_.swap(after_);
        else hash(q, before_);
        layout_of_after_.clear();
        armed_ = true;
    }

    // behind it, with the op as recorded
    void after(sycl::queue& q, const CapturedOp& op) {
        if (!armed_) return;
        armed_ = false;
        if (!op.declared) { ++undeclared_; return; }
        ++checked_;
        q.wait_and_throw();
        hash(q, after_);
        layout_of_after_ = watched_;
        if (before_ == after_) return;
        std::size_t block = 0, found = 0;
        for (const auto& [first, last] : watched_)
            for (std::uintptr_t p = first; p < last; p += 64, ++block) {
                if (before_[block] == after_[block]) continue;
                const std::uintptr_t end = std::min<std::uintptr_t>(p + 64, last);
                bool declared = false;
                for (const auto& r : op.access.ranges) {
                    const auto at = reinterpret_cast<std::uintptr_t>(r.at);
                    if (r.access != native::Access::read && at < end && p < at + r.bytes) { declared = true; break; }
                }
                if (declared || found++) continue;
                std::string where = "in no binding of the launch";
                for (std::size_t i = 0; i < op.dispatches.size(); ++i)
                    for (int b = 0; b < 12; ++b) {
                        const View& v = op.dispatches[i].bindings[b];
                        if (!v.base) continue;
                        const auto at = reinterpret_cast<std::uintptr_t>(v.base + v.offset);
                        if (p >= at && p < at + v.range) where = "dispatch " + std::to_string(i) + " binding " + std::to_string(b) + " + " + std::to_string(p - at);
                    }
                std::fprintf(stderr, "capture check: write outside its declaration: %s (layer %d): %s\n", op.label.c_str(), op.layer, where.c_str());
            }
        errors_ += found != 0;
    }

    std::string report() const {
        std::uint64_t bytes = 0;
        for (const auto& [first, last] : watched_) bytes += last - first;
        std::uint64_t left = 0;
        for (const auto& [first, last] : left_) left += last - first;
        return "capture check: " + std::to_string(checked_) + " launches checked, " + std::to_string(undeclared_) + " not declared, " +
               std::to_string(errors_) + " with writes outside their declaration; " + std::to_string(bytes >> 20) + " MiB watched at the end, " +
               std::to_string(left >> 20) + " MiB of bindings above the cap not watched";
    }

    // SHIFTER_SYCL_CAPTURE_CHECK_READS=1: the control for reads. On the idle card, behind the comparison, the pass runs once more in
    // order and every declared launch runs twice: as it is, then with every byte of its bindings that NO declared range touches set
    // to 1 (in range as an index, a count or a page; as a float next to nothing), restored behind. What it wrote must be the same
    // both times; a difference is a read that the declaration lacks. Set to 1: bindings up to the cap, less everything a declaration
    // of the pass calls weights. Compared: declared writes up to the cap (more: the K/V cache, not compared). SHIFTER_SYCL_CAPTURE_
    // READ_DROP=<part of a label>,... takes out of those launches' declarations the first state read that no other declared range
    // touches: they must then differ.
    // `run` makes one op of the pass on `q`. The card ends with the bytes of the pass.
    static bool reads_wanted() {
        const char* s = shifter::host::sycl_diagnostics.capture_check_reads.get();
        return s && *s && *s != '0';
    }

    template <class Run> static std::string check_reads(sycl::queue& q, const CapturedPass& pass, Run run) {
        const std::uint64_t cap = cap_bytes();
        const char* drop = shifter::host::sycl_diagnostics.capture_read_drop.get();
        Set weights;
        for (const auto& op : pass.ops)
            if (op.declared)
                for (const auto& r : op.access.ranges)
                    if (r.kind != native::Kind::state && r.at && r.bytes) add(weights, r.at, r.bytes);
        const auto inside = [&](std::uintptr_t first, std::uintptr_t last) {      // preflight: both ends in an allocation of this context
            return sycl::get_pointer_type(reinterpret_cast<const void*>(first), q.get_context()) != sycl::usm::alloc::unknown &&
                   sycl::get_pointer_type(reinterpret_cast<const void*>(last - 1), q.get_context()) != sycl::usm::alloc::unknown;
        };
        using Parts = std::vector<std::pair<std::uintptr_t, std::uintptr_t>>;
        using Bytes = std::vector<std::vector<std::uint8_t>>;
        const auto save = [&](const Parts& parts) {
            Bytes out;
            for (const auto& [first, last] : parts) {
                out.emplace_back(last - first);
                q.memcpy(out.back().data(), reinterpret_cast<const void*>(first), last - first);
            }
            q.wait_and_throw();
            return out;
        };
        const auto put = [&](const Parts& parts, const Bytes& bytes) {
            for (std::size_t i = 0; i < parts.size(); ++i)
                q.memcpy(reinterpret_cast<void*>(parts[i].first), bytes[i].data(), bytes[i].size());
            q.wait_and_throw();
        };
        std::vector<std::string> names;          // READ_DROP's parts
        for (std::string rest = drop ? drop : ""; !rest.empty();) {
            const std::size_t comma = std::min(rest.find(','), rest.size());
            if (comma) names.push_back(rest.substr(0, comma));
            rest.erase(0, comma + 1);
        }
        std::vector<std::size_t> dropped_in(names.size()), differ_in(names.size());
        std::size_t twice = 0, differ = 0, large = 0, dropped = 0;
        std::uint64_t poisoned = 0;
        std::string report;
        for (const auto& op : pass.ops) {
            if (op.kind != CapturedOp::Kind::launch || !op.declared) { run(q, op); q.wait_and_throw(); continue; }
            std::vector<native::Range> ranges = op.access.ranges;
            std::size_t without = names.size();     // the name that took a read out of this launch
            for (std::size_t n = 0; n < names.size() && without == names.size(); ++n) {
                if (op.label.find(names[n]) == std::string::npos) continue;
                for (auto it = ranges.begin(); it != ranges.end(); ++it) {
                    if (it->access != native::Access::read || it->kind != native::Kind::state || !it->bytes) continue;
                    bool alone = true;
                    for (const auto& other : ranges)
                        alone &= &other == &*it || !other.bytes || other.at >= it->at + it->bytes || it->at >= other.at + other.bytes;
                    if (!alone) continue;
                    ranges.erase(it);
                    without = n, ++dropped_in[n], ++dropped;
                    break;
                }
            }
            Set declared, written, bound;
            for (const auto& r : ranges)
                if (r.at && r.bytes) {
                    add(declared, r.at, r.bytes);
                    if (r.access != native::Access::read) add(written, r.at, r.bytes);
                }
            for (const auto& d : op.dispatches)
                for (int b = 0; b < 12; ++b) {
                    const View& v = d.bindings[b];
                    if (!v.base || !v.range || v.range > cap) continue;
                    const auto first = reinterpret_cast<std::uintptr_t>(v.base + v.offset);
                    if (inside(first, first + v.range)) add(bound, v.base + v.offset, v.range);
                }
            Parts out, poison;
            bool too_large = false;
            for (const auto& [first, last] : written)
                if (last - first <= cap && inside(first, last)) out.emplace_back(first, last);
                else too_large = true;
            large += too_large;
            // bound less declared and weights, in whole words
            Set taken = declared;
            for (const auto& [first, last] : weights) add(taken, reinterpret_cast<const std::byte*>(first), last - first);
            for (const auto& [begin, end] : bound) {
                const auto take = [&](std::uintptr_t first, std::uintptr_t last) {
                    first = (first + 3) & ~std::uintptr_t(3);
                    last &= ~std::uintptr_t(3);
                    if (first < last) poison.emplace_back(first, last), poisoned += last - first;
                };
                std::uintptr_t first = begin;
                auto t = taken.upper_bound(first);
                if (t != taken.begin()) --t;
                for (; t != taken.end() && t->first < end; ++t) {
                    if (t->second <= first) continue;
                    if (t->first > first) take(first, t->first);
                    first = t->second;
                    if (first >= end) break;
                }
                if (first < end) take(first, end);
            }
            const Bytes before = save(out);
            run(q, op);
            q.wait_and_throw();
            const Bytes plain = save(out);
            put(out, before);
            const Bytes kept = save(poison);
            for (const auto& [first, last] : poison) q.fill(reinterpret_cast<std::uint32_t*>(first), std::uint32_t(1), (last - first) / 4);
            q.wait_and_throw();
            run(q, op);
            q.wait_and_throw();
            const Bytes second = save(out);
            put(poison, kept);
            ++twice;
            for (std::size_t i = 0; i < out.size(); ++i) {
                if (plain[i] == second[i]) continue;
                const auto at = std::mismatch(plain[i].begin(), plain[i].end(), second[i].begin()).first - plain[i].begin();
                if (without < names.size()) ++differ_in[without];
                if (differ++ < 20)
                    report += "\nread check: DIFFERENT: " + op.label + " (layer " + std::to_string(op.layer) + ")" + (without < names.size() ? ", a read dropped on purpose" : "") +
                              ": written range " + std::to_string(i) + " + " + std::to_string(at);
                put(out, plain);
                break;
            }
        }
        for (std::size_t n = 0; n < names.size(); ++n)
            report += "\nread check: dropped " + names[n] + ": " + std::to_string(dropped_in[n]) + " launches, " + std::to_string(differ_in[n]) + " differ";
        return report + "\nread check: " + std::to_string(twice) + " launches run twice, " + std::to_string(differ) + " differ, " + std::to_string(dropped) +
               " with a read dropped on purpose; " + std::to_string(large) + " with a write above the cap not compared; " +
               std::to_string(poisoned >> 20) + " MiB set to 1 in all";
    }

private:
    static std::uint64_t cap_bytes() {
        const char* s = shifter::host::sycl_diagnostics.capture_check_mib.get();
        return std::uint64_t(s ? std::atoi(s) : 256) << 20;
    }

    using Set = std::map<std::uintptr_t, std::uintptr_t>;     // begin -> end, never touching

    static void add(Set& set, const std::byte* at, std::uint64_t bytes) {
        std::uintptr_t first = reinterpret_cast<std::uintptr_t>(at), last = first + bytes;
        auto it = set.upper_bound(first);
        if (it != set.begin() && std::prev(it)->second >= first) --it;
        while (it != set.end() && it->first <= last) {
            first = std::min(first, it->first);
            last = std::max(last, it->second);
            it = set.erase(it);
        }
        set.emplace(first, last);
    }

    // the views less the weights, in whole words
    void lay_out() {
        watched_.clear();
        blocks_ = 0;
        const auto put = [&](std::uintptr_t first, std::uintptr_t last) {
            first = (first + 3) & ~std::uintptr_t(3);
            last &= ~std::uintptr_t(3);
            if (first >= last) return;
            watched_.emplace_back(first, last);
            blocks_ += (last - first + 63) / 64;
        };
        for (const auto& [begin, end] : views_) {
            std::uintptr_t first = begin;
            auto w = weights_.upper_bound(first);
            if (w != weights_.begin()) --w;
            for (; w != weights_.end() && w->first < end; ++w) {
                if (w->second <= first) continue;
                if (w->first > first) put(first, w->first);
                first = w->second;
                if (first >= end) break;
            }
            if (first < end) put(first, end);
        }
    }

    void hash(sycl::queue& q, std::vector<std::uint64_t>& out) {
        out.assign(blocks_, 0);
        if (!blocks_) return;
        std::uint64_t* card = sycl::malloc_device<std::uint64_t>(blocks_, q);      // across PCIe in one copy, not in 8-byte writes
        if (!card) throw std::runtime_error("capture check: no memory for the hashes");
        std::size_t done = 0;
        for (const auto& [first, last] : watched_) {
            const std::size_t count = (last - first + 63) / 64, total = (last - first) / 4;
            const auto* words = reinterpret_cast<const std::uint32_t*>(first);
            std::uint64_t* into = card + done;
            q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) {
                std::uint64_t h = 1469598103934665603ull;
                for (std::size_t w = i[0] * 16; w < i[0] * 16 + 16 && w < total; ++w) h = (h ^ words[w]) * 1099511628211ull;
                into[i[0]] = h;
            });
            done += count;
        }
        q.wait_and_throw();
        q.memcpy(out.data(), card, blocks_ * sizeof(std::uint64_t)).wait_and_throw();
        sycl::free(card, q);
    }

    Set views_, weights_, left_;
    std::vector<std::pair<std::uintptr_t, std::uintptr_t>> watched_, layout_of_after_;
    std::vector<std::uint64_t> before_, after_;
    std::size_t blocks_ = 0, checked_ = 0, undeclared_ = 0, errors_ = 0;
    bool armed_ = false;
};

}  // namespace shifter_sycl
