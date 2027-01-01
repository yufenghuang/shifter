#include "read_ahead_plan.h"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <utility>

namespace shifter_sycl::native {
namespace {
constexpr std::size_t kSpans = 6;                                    // StreamAhead::kSpans
constexpr std::uint64_t kChunk = 512, kMostBytes = 16u << 20;        // StreamAhead::kChunk, kMaxChunks

// Bytes a launch moves. How much of named weights it reads is not known here: as much as the memory can give in its time.
std::uint64_t traffic(const Work& l, const AheadLimits& m) {
    std::uint64_t n = 0;
    bool named = false;
    for (const auto& r : l.ranges) {
        if (r.kind == Kind::named) named = true;
        else n += r.access == Access::update ? 2 * r.bytes : r.bytes;
    }
    return named ? std::max(n, l.times.cold_us > 0 ? std::uint64_t(l.times.cold_us * m.mb_us * 1e6f) : m.l2_bytes) : n;
}

float curve(const std::vector<std::pair<float, float>>& points, float x) {
    if (x <= points.front().first) return points.front().second * x / points.front().first;
    for (std::size_t i = 1; i < points.size(); ++i)
        if (x <= points[i].first) {
            const auto [x0, y0] = points[i - 1];
            const auto [x1, y1] = points[i];
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0);
        }
    return points.back().second;
}
// MB/us of a reader with so many KB in flight on shared cores, or on so many cores of its own.
float spread_rate(float kb) { return curve({{64, .166f}, {128, .272f}, {192, .427f}, {240, .467f}, {384, .513f}, {448, .579f}, {544, .595f}}, kb); }
float packed_rate(float cores) { return curve({{1, .065f}, {4, .227f}, {8, .434f}, {10, .539f}, {13, .592f}}, cores); }

// Reader threads a core that leave every work-group of `l` a place at the same time.
std::uint32_t spread_room(const Work& l, const AheadLimits& m) {
    const std::uint32_t a_core = (l.shape.groups + m.cores - 1) / m.cores;
    if (l.shape.slm && a_core > m.core_slm / l.shape.slm) return 0;
    const std::uint32_t used = a_core * l.shape.threads;
    return used < m.core_threads ? m.core_threads - used : 0;
}
// A launch that waits in its kernel is on the card together with the one in front of it, and a reader behind it starts beside both.
Work held(const std::vector<Work>& ls, std::size_t k) {
    Work l = ls[k];
    if (!k || !l.waits || !l.early_bytes) return l;
    const Shape& a = ls[k - 1].shape;
    if (!a.groups || !a.threads) { l.shape.threads = 1u << 16; return l; }            // not known: no room
    l.shape = {a.groups + l.shape.groups, std::max(a.threads, l.shape.threads), std::max(a.slm, l.shape.slm), 128};
    l.signals += ls[k - 1].signals;
    return l;
}
// Cores `l` leaves empty: the hardware puts its groups on as many cores as it can.
std::uint32_t packed_room(const Work& l, const AheadLimits& m) { return l.shape.groups < m.cores ? m.cores - l.shape.groups : 0; }

struct Reader { bool packed; std::uint32_t threads, group, chunk; float rate; };

// The shape of a reader that stays beside launches [i, end).
Reader reader_shape(const std::vector<Work>& ls, std::size_t i, std::size_t end, bool packed, const AheadLimits& m) {
    std::uint32_t room = packed ? 13u : m.core_threads, flight = m.flight;
    float own = 0;
    for (std::size_t k = i; k < end; ++k) {
        const Work here = held(ls, k);
        room = std::min(room, packed ? packed_room(here, m) : spread_room(here, m));
        own = std::max(own, float(traffic(ls[k], m)) / ls[k].times.cold_us * m.latency_us);
        if (here.signals) flight = m.flight_signals;
    }
    const auto allowed = [&](std::uint32_t threads, std::uint32_t group) { return !m.allowed || m.allowed(std::uint32_t(i), threads, group); };
    while (packed && room && !allowed(room * m.core_threads, m.core_threads)) --room;
    if (packed) return {true, room * m.core_threads, m.core_threads, 512, room ? packed_rate(float(room)) : 0.f};
    flight = float(flight) > own ? std::uint32_t(float(flight) - own) : 0u;
    const std::uint32_t most = room * m.cores, chunk = most < flight / 256 ? 512 : 256;
    std::uint32_t threads = std::min(most, flight / chunk) / m.cores * m.cores;
    while (threads && !allowed(threads, 1)) threads -= m.cores;
    return {false, threads, 1, chunk, threads ? spread_rate(float(threads * chunk) / 1024.f) : 0.f};
}

struct Want { std::uint32_t launch, range; float worth, share; std::uint64_t from, bytes; };
}  // namespace

std::vector<AheadRead> plan_read_ahead(const std::vector<Work>& ls, const AheadLimits& m) {
    std::vector<AheadRead> plan;
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint64_t> done;       // bytes of a range that are asked for already
    std::vector<float> saved(ls.size(), 0.f);
    for (std::uint32_t k = 0; k < ls.size(); ++k) {                              // what the launch asks for itself in front of its wait
        std::uint64_t early = ls[k].early_bytes;
        for (std::uint32_t r = 0; r < ls[k].ranges.size() && early; ++r) {
            if (ls[k].ranges[r].kind != Kind::weight) continue;
            const std::uint64_t n = std::min(early, ls[k].ranges[r].bytes);
            done[{k, r}] = n, early -= n;
        }
    }
    const auto open = [&](std::size_t k) {
        const Work& l = ls[k];
        if (!l.shape.groups || !l.shape.threads || l.shape.registers != 128 || l.times.cold_us <= 0) return false;
        return float(traffic(l, m)) * 1e-6f <= m.bound * l.times.cold_us * m.mb_us;
    };

    const auto fill = [&](std::size_t i, std::size_t end, const Reader& s) {
        AheadRead read;
        read.behind = std::uint32_t(i), read.until = std::uint32_t(end), read.threads = s.threads, read.group = s.group, read.chunk = s.chunk;
        std::vector<float> begin(end - i + 1, 0.f), taken(end - i + 1, 0.f);     // us since launch i; MB the launches themselves move until then
        for (std::size_t k = i; k < end; ++k) begin[k - i + 1] = begin[k - i] + ls[k].times.cold_us, taken[k - i + 1] = taken[k - i] + float(traffic(ls[k], m)) * 1e-6f;
        const auto room = [&](std::size_t k) {                                   // bytes that can have arrived when launch k begins
            const std::size_t at = std::min(k, end) - i;
            const float mb = std::min(s.rate * (std::min(begin[at], m.start_us + m.limit_us) - m.start_us), m.mb_us * begin[at] - taken[at]);
            return mb <= 0 ? std::uint64_t(0) : std::uint64_t(mb * 1e6f);
        };
        std::vector<Want> wants;
        std::uint64_t passed = traffic(ls[i], m);
        for (std::size_t k = i + 1; k < ls.size() && passed < m.l2_bytes; passed += traffic(ls[k], m), ++k) {
            const Work& l = ls[k];
            const float most = l.times.warm_us > 0 ? l.times.cold_us - l.times.warm_us : 0.f;
            std::uint64_t all = 0;
            for (const auto& r : l.ranges) if (r.kind == Kind::weight) all += r.bytes;
            if (most <= 0 || !all) continue;
            for (std::uint32_t r = 0; r < l.ranges.size(); ++r) {
                const Range& w = l.ranges[r];
                const auto it = done.find({std::uint32_t(k), r});
                const std::uint64_t unit = w.blocks > 1 ? kChunk * w.blocks : kChunk, from = it == done.end() ? 0 : (it->second + unit - 1) / unit * unit;
                if (w.kind != Kind::weight || !w.resident || !w.at || w.bytes <= from) continue;
                wants.push_back({std::uint32_t(k), r, 1.f / m.mb_us, most / (float(all) * 1e-6f), from, std::min(w.bytes - from, m.l2_bytes - passed)});
            }
        }
        // The surest gain first: the larger share of a launch's time that its weights take.
        std::stable_sort(wants.begin(), wants.end(), [](const Want& a, const Want& b) { return a.share > b.share; });
        std::vector<Want> took;
        std::vector<float> gain = saved;
        float high = 0, low = 0;
        std::uint64_t all = 0;
        for (Want w : wants) {
            if (took.size() == kSpans) break;
            std::uint64_t left = std::min(w.bytes, std::min(kMostBytes, m.l2_bytes) - all);
            // The spans are read in the order of need, so this one also delays all that are needed later.
            std::size_t last = std::max<std::size_t>(end, w.launch);
            for (const auto& t : took) last = std::max<std::size_t>(last, t.launch);
            for (std::size_t k = w.launch; k <= last; ++k) {
                std::uint64_t before = 0;
                for (const auto& t : took) if (t.launch <= k) before += t.bytes;
                const std::uint64_t has = room(k);
                left = std::min(left, has > before ? has - before : 0);
            }
            const float rest = ls[w.launch].times.cold_us - ls[w.launch].times.warm_us - gain[w.launch];
            if (rest <= 0) continue;
            const Range& range = ls[w.launch].ranges[w.range];
            const bool blocks = range.blocks > 1;
            const std::uint64_t unit = blocks ? kChunk * range.blocks : kChunk;
            left = left / unit * unit;
            if (left < m.least_bytes) continue;
            w.bytes = left;
            const float mb = float(left) * 1e-6f, us = std::min(rest, w.worth * mb);
            gain[w.launch] += us, high += us, low += std::min(us, w.share * mb), all += left;
            took.push_back(w);
        }
        std::stable_sort(took.begin(), took.end(), [](const Want& a, const Want& b) { return a.launch < b.launch; });
        for (const auto& t : took) {
            const Range& r = ls[t.launch].ranges[t.range];
            const bool blocks = r.blocks > 1;
            read.spans.push_back({r.at + (blocks ? t.from / r.blocks : t.from), t.bytes, blocks ? r.blocks : 0u, blocks ? r.block_bytes : 0u, t.launch});
        }
        read.high_us = high - m.launch_us;
        read.low_us = low - m.launch_us - m.slow_us_mb * float(all) * 1e-6f;
        read.limit = std::max(1u, std::uint32_t(std::min(begin.back(), m.limit_us) * m.ticks_us));
        return std::pair{read, took};
    };

    for (std::size_t i = 0; i < ls.size();) {
        std::pair<AheadRead, std::vector<Want>> best;
        for (const bool packed : {true, false})                                  // packed first: at equal worth it leaves the cores of the others alone
            for (std::size_t end = i + 1; end < ls.size() && open(end - 1); ++end) {
                const Reader s = reader_shape(ls, i, end, packed, m);
                if (!s.threads) break;
                auto r = fill(i, end, s);
                if (!r.second.empty() && r.first.high_us > best.first.high_us + 0.25f) best = std::move(r);
            }
        if (best.second.empty() || best.first.high_us < m.least_us) { ++i; continue; }
        for (const auto& t : best.second) {
            done[{t.launch, t.range}] = t.from + t.bytes;
            saved[t.launch] = std::min(ls[t.launch].times.cold_us - ls[t.launch].times.warm_us, saved[t.launch] + t.worth * float(t.bytes) * 1e-6f);
        }
        i = best.first.until;
        plan.push_back(std::move(best.first));
    }
    return plan;
}

std::vector<AheadSite> name_ahead_sites(std::vector<AheadRead>& plan, const std::vector<Work>& ls) {
    std::vector<AheadSite> sites;
    for (auto& p : plan)
        for (auto& s : p.spans) {
            const std::string name = std::string(ls.at(p.behind).name) + " > " + ls.at(s.consumer).name;
            std::size_t n = 0;
            while (n < sites.size() && sites[n].name != name) ++n;
            if (n == sites.size()) sites.push_back({name});
            ++sites[n].spans, sites[n].bytes += s.bytes, s.site = std::uint32_t(n);
        }
    return sites;
}

void leave_out_sites(std::vector<AheadRead>& plan, std::size_t sites, const std::string& off) {
    std::vector<bool> out(sites, off == "all");
    for (std::size_t at = 0; !off.empty() && off != "all" && at <= off.size();) {
        const std::size_t end = std::min(off.find(',', at), off.size());
        const std::string part = off.substr(at, end - at);
        const std::size_t dash = part.find('-');
        const auto number = [&](const std::string& t) {
            if (t.empty() || t.size() > 4 || t.find_first_not_of("0123456789") != std::string::npos || std::stoul(t) >= sites) throw std::invalid_argument("read-ahead sites: " + off);
            return std::stoul(t);
        };
        const std::size_t a = number(part.substr(0, dash)), b = dash == std::string::npos ? a : number(part.substr(dash + 1));
        if (b < a) throw std::invalid_argument("read-ahead sites: " + off);
        for (std::size_t n = a; n <= b; ++n) out[n] = true;
        at = end + 1;
    }
    for (auto& p : plan) std::erase_if(p.spans, [&](const AheadSpan& s) { return out.at(s.site); });
    std::erase_if(plan, [](const AheadRead& p) { return p.spans.empty(); });
}

}  // namespace shifter_sycl::native
