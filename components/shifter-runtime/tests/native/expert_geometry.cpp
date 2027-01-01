// The shared host mechanisms of the expert cache for any layer geometry, moving real bytes as a backend does: the
// driver places experts, the store keeps the rest in RAM, and after every step each expert must be readable, with its
// own bytes, from the slot or the block that the directories name.
//   expert_geometry <file> <layers> <experts> <paths> <bytes of an expert> <VRAM experts per layer> <RAM blocks per layer>
// Prints "ok <swaps> <exchanges> <moved by resizes>".
#include "shifter/recipes/shared/native/common/expert_admission.h"
#include "shifter/recipes/shared/native/common/expert_flags.h"
#include "shifter/recipes/shared/native/common/host_store.h"
#include "shifter/recipes/shared/native/common/miss_assignment.h"
#include "shifter/recipes/shared/native/common/residency_driver.h"
#include "shifter/recipes/shared/native/common/slot_directory.h"

#include <cstdio>
#include <fstream>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <utility>

using namespace shifter_native;

static void expect(bool value, const char* what) {
    if (!value) throw std::runtime_error(what);
}
template<class Error, class Call> static void refuses(Call&& call, const char* what) {
    try { call(); } catch (const Error&) { return; }
    throw std::runtime_error(std::string("accepted ") + what);
}

using Bytes = std::vector<std::byte>;
static Bytes pattern(int layer, int expert, std::size_t bytes) {
    std::mt19937 rng(unsigned(layer * 7919 + expert));
    Bytes out(bytes);
    for (auto& b : out) b = std::byte(rng() & 255);
    return out;
}

// Two layers' worth of helpers a visit uses beside the policy.
static void check_visit_helpers(int experts, int paths) {
    const std::uint32_t last = std::uint32_t(experts - 1);
    std::vector<int> forward(experts, -1);
    forward[last] = 0;
    slots::ExpertAdmission admission;
    slots::ExpertFlags keep(experts), cpu(experts);
    const std::vector<std::uint32_t> visit{0, last / 2, last};
    admission.classify(visit, forward, 1, keep);
    expect(keep[last] && !keep[0], "admission of the last expert");
    admission.classify(visit, forward, 2, keep);
    expect(keep[0] && keep[last / 2], "admission after a second use");
    refuses<std::invalid_argument>([&] { admission.classify(std::vector<std::uint32_t>{last + 1}, forward, 3, keep); }, "an expert past the end");

    // Every active expert of a token misses; the lowest IDs go to the CPU, whatever their order and however many.
    std::vector<std::uint32_t> routes(paths);
    for (int i = 0; i < paths; ++i) routes[i] = last - std::uint32_t(i);
    const auto mask = paths == 64 ? ~0ull : (1ull << paths) - 1;
    assignment::MissRule rule;
    rule.configure({117, 300, 8, 0}, std::min(paths, 31));
    const auto one = rule.decode_routes(std::span<const std::uint32_t>(routes), mask, -1);
    const auto count = rule.choose_cpu_experts(std::span<const std::uint32_t>(routes), mask, cpu);
    expect((one.cpu | one.stage) == mask && !(one.cpu & one.stage), "each route has one owner");
    expect(std::popcount(one.cpu) == count && count == assignment::assign(rule.cost, paths).cpu, "both rules agree");
    for (int i = 0; i < paths; ++i) expect(cpu[routes[i]] == bool(one.cpu >> i & 1), "the same experts");
    for (int i = 0; i < paths; ++i) expect(bool(one.cpu >> i & 1) == (i >= paths - count), "the lowest IDs");
    refuses<std::invalid_argument>([&] { rule.choose_cpu_experts(std::span<const std::uint32_t>(routes), mask, std::span<bool>(cpu).first(last)); }, "a flag table that is too small");
    std::vector<std::uint32_t> wide(65);
    refuses<std::invalid_argument>([&] { rule.choose_cpu_experts(std::span<const std::uint32_t>(wide), 1, cpu); }, "more routes than a visit's mask");
    refuses<std::invalid_argument>([&] { rule.decode_routes(std::span<const std::uint32_t>(routes).first(1), 2, -1); }, "a miss without a route");
    const auto visits = assignment::decode_cpu_visits(rule.cost, -1, paths < 32 ? paths : 31);
    for (int n = 1; n <= std::min(paths, 31); ++n)
        expect(bool(visits >> n & 1) == (assignment::cpu_count(rule.cost, n, -1) > 0), "the router's table");

    // The per-layer LRU directory, driven to exhaustion: more needed experts than slots.
    const int quota = std::max(1, paths / 2);
    slots::SlotDirectory directory{std::vector<int>(quota, -1), std::vector<std::uint64_t>(quota)};
    std::vector<int> map(experts, -1), next = map, owners = directory.owners;
    slots::ExpertFlags needed(experts), misses(experts);
    slots::mark_needed(std::vector<int>(routes.begin(), routes.end()), needed);
    const auto result = slots::assign_slots(directory, map, next, owners, needed, misses, quota, 1);
    expect(result.misses == paths && std::ranges::count_if(next, [](int s) { return s >= 0; }) == quota, "a full directory");
    refuses<std::runtime_error>([&] { slots::mark_needed(std::vector<int>{experts}, needed); }, "a slot key past the end");
    refuses<std::runtime_error>([&] { slots::mark_needed(std::vector<int>{-1}, needed); }, "a negative slot key");
}

struct Backend {                       // what a device backend holds, in host memory
    int layers, experts, paths;
    std::vector<std::size_t> bytes;    // of one expert, per layer
    host::FileReader file;
    host::ExpertStore store;
    Bytes pool;
    residency::Driver driver;
    std::vector<std::vector<int>> forward, owners;
    std::vector<std::vector<Bytes>> planes;           // [layer][slot]
    std::vector<residency::Swap> uploads;
    std::vector<residency::Publication> leaving;
    int swaps = 0, exchanges = 0, moved = 0;

    void upload(int layer, int expert, int slot) {
        Bytes out(bytes[layer]);
        store.read_plane(layer, 0, expert, out.data());
        planes[layer].at(slot) = std::move(out);
    }
    void publish(const residency::Publication& p) {
        if (p.move == residency::Move::Promote) {     // its block receives the victim, which stays resident meanwhile
            leaving.push_back(p);
            std::ranges::copy(planes[p.layer].at(p.victim_slot), const_cast<std::byte*>(store.pointer(p.layer, 0, p.expert)));
            store.transfer_block(p.layer, p.expert, p.victim);
            ++exchanges;
        }
        residency::publish_swap(p, forward[p.layer].data(), owners[p.layer].data());
    }
    void begin() { for (const auto& p : driver.begin_step()) publish(p); }
    void end(std::span<const residency::Route> routes) {
        for (const auto& s : driver.end_step(routes).issued) { upload(s.layer, s.expert, s.slot); ++swaps; }
    }
    void check(bool whole) const {
        for (int l = 0; l < layers; ++l) {
            std::set<int> used;
            for (int e = 0; e < experts; ++e) {
                const int slot = forward[l][e];
                if (slot >= 0) {
                    expect(owners[l].at(slot) == e && used.insert(slot).second, "one owner per slot");
                    expect(planes[l][slot] == pattern(l, e, bytes[l]), "a resident expert's bytes");
                } else if (const auto* block = store.pointer(l, 0, e)) {
                    expect(std::ranges::equal(std::span(block, bytes[l]), pattern(l, e, bytes[l])), "an expert's RAM bytes");
                } else {
                    expect(!whole, "an expert that is nowhere");
                    Bytes out(bytes[l]);
                    store.read_plane(l, 0, e, out.data());
                    expect(out == pattern(l, e, bytes[l]), "an expert's file bytes");
                }
            }
        }
    }
};

int main(int argc, char** argv) try {
    expect(argc == 8, "arguments");
    Backend b;
    b.layers = std::atoi(argv[2]); b.experts = std::atoi(argv[3]); b.paths = std::atoi(argv[4]);
    const std::size_t size = std::atoi(argv[5]);
    const int resident = std::atoi(argv[6]), blocks = std::atoi(argv[7]);
    check_visit_helpers(b.experts, b.paths);

    // Layers differ in the size of their experts, as mixed quantization makes them.
    std::vector<std::uint64_t> at;
    {
        std::ofstream out(argv[1], std::ios::binary);
        std::uint64_t offset = 0;
        for (int l = 0; l < b.layers; ++l) {
            b.bytes.push_back(size + (l % 2 ? size / 4 : 0));
            at.push_back(offset);
            for (int e = 0; e < b.experts; ++e) {
                const auto data = pattern(l, e, b.bytes[l]);
                out.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
            }
            offset += b.bytes[l] * b.experts;
        }
    }
    b.file.open(argv[1], 4);
    const auto block = std::ranges::max(b.bytes);
    b.store.configure(&b.file, b.layers, b.experts, block, 1 << 20);
    for (int l = 0; l < b.layers; ++l) b.store.add_layer(l, {{0, b.bytes[l], at[l]}});
    const unsigned pool = unsigned(blocks * b.layers);
    b.pool.resize(block * pool);
    b.store.set_memory({b.pool.data()}, pool);

    std::vector<residency::Driver::Layer> geometry;
    for (int l = 0; l < b.layers; ++l) geometry.push_back({std::size_t(100 + l), b.bytes[l]});
    const auto sum = std::accumulate(b.bytes.begin(), b.bytes.end(), std::uint64_t(0));
    residency::Parameters p;
    p.hysteresis = residency::kHeatOne; p.budget_bytes = 4 * block;
    p.ram_victims = p.exchange = true;
    auto& d = b.driver;
    refuses<std::invalid_argument>([&] { d.configure({}, b.experts, sum, 1, p); }, "a driver without layers");
    refuses<std::invalid_argument>([&] { d.configure(geometry, 0, sum, 1, p); }, "a driver without experts");
    refuses<std::invalid_argument>([&] { d.configure(geometry, b.experts, sum, 0, p); }, "a driver without slots");
    d.configure(geometry, b.experts, sum * (resident + 1), b.experts - 1, p);
    refuses<std::invalid_argument>([&] { d.seed(100, std::vector<std::uint32_t>{std::uint32_t(b.experts)}, b.paths); }, "a seed route past the end");
    refuses<std::invalid_argument>([&] { d.seed_counts(100, b.experts, 1, 1); }, "a seed count past the end");

    std::mt19937 rng(7);
    std::vector<std::vector<int>> favourites(b.layers);
    const auto favourite = [&] { return rng() % 5 ? int(rng() % b.experts) : (rng() % 2 ? 0 : b.experts - 1); };
    for (auto& f : favourites) for (int i = 0; i < b.paths * 2; ++i) f.push_back(favourite());
    const auto token = [&](int layer) {                // distinct active experts of one token
        std::set<int> out;
        while (int(out.size()) < b.paths) out.insert(rng() % 4 ? favourites[layer][rng() % favourites[layer].size()] : int(rng() % b.experts));
        return out;
    };
    for (int l = 0; l < b.layers; ++l) {
        std::vector<std::uint32_t> prompt;
        for (int t = 0; t < 32; ++t) for (int e : token(l)) prompt.push_back(std::uint32_t(e));
        d.seed(100 + l, prompt, b.paths);
    }
    const auto fill = d.fill();
    b.store.repack(d.plan_ram(std::uint64_t(pool) * block, block));
    b.forward.assign(b.layers, std::vector<int>(b.experts, -1));
    for (int l = 0; l < b.layers; ++l) {
        b.owners.emplace_back(d.capacity(100 + l) + d.spares(), -1);
        b.planes.emplace_back(d.capacity(100 + l) + d.spares());
    }
    for (const auto& q : fill) {
        b.upload(q.layer, q.expert, q.slot);
        b.forward[q.layer][q.expert] = q.slot;
        b.owners[q.layer][q.slot] = q.expert;
    }
    std::uint64_t used = 0;
    for (int l = 0; l < b.layers; ++l) used += b.bytes[l] * (d.capacity(100 + l) + d.spares());
    expect(used <= d.grant(), "the fill stays inside its grant");
    const bool whole = resident + blocks >= b.experts + 1;
    b.check(whole);

    for (int step = 0; step < 240; ++step) {
        if (step % 30 == 29) for (auto& f : favourites) for (auto& e : f) if (rng() % 2) e = favourite();
        b.begin();
        std::vector<residency::Route> routes;
        for (int l = 0; l < b.layers; ++l) for (int e : token(l)) routes.push_back({l, e, 1});
        b.end(routes);
        if (step % 60 == 40) {                         // another share of the card, from very little to almost everything
            while (d.busy()) for (const auto& q : d.publish_all()) b.publish(q);
            const std::array<int, 4> shares{2, resident * 2, 3, resident};
            const auto moves = d.resize(sum * (std::min(shares[std::size_t(step / 60)], b.experts - 1) + 1));
            for (std::size_t i = 0; i < moves.size();) {
                const int l = moves[i].layer, slots = d.capacity(100 + l) + d.spares();
                auto old = std::exchange(b.planes[l], std::vector<Bytes>(slots));
                std::ranges::fill(b.forward[l], -1);
                b.owners[l].assign(slots, -1);
                for (; i < moves.size() && moves[i].layer == l; ++i, ++b.moved) {
                    const auto& m = moves[i];
                    if (m.from < 0) b.upload(l, m.expert, m.slot);
                    else b.planes[l].at(m.slot) = old.at(m.from);
                    b.forward[l][m.expert] = m.slot;
                    b.owners[l].at(m.slot) = m.expert;
                }
            }
        }
        if (step % 20 == 0 || step % 60 == 40) b.check(whole);
    }
    for (const residency::Route bad : {residency::Route{0, b.experts, 1}, {0, -1, 1}, {b.layers, 0, 1}, {-1, 0, 1}})
        refuses<std::invalid_argument>([&] { d.end_step(std::array{residency::Route{0, 0, 1}, bad}); }, "a route outside the geometry");
    refuses<std::invalid_argument>([&] { b.store.repack({{b.experts}}); }, "a kept expert past the end");
    refuses<std::invalid_argument>([&] { b.store.transfer_block(0, 0, b.experts); }, "an exchange past the end");
    while (d.busy()) for (const auto& q : d.publish_all()) b.publish(q);
    b.check(whole);
    d.discard();
    expect(!d.filled() && d.configured(), "a discarded placement");
    std::printf("ok %d %d %d\n", b.swaps, b.exchanges, b.moved);
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
