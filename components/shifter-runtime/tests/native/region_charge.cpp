// Two programs on one card, through the class that allocates for them: whatever happens, program, card and regions name the same bytes.
//   region_charge <seed> <steps>. No GPU and no model.
#include "shifter/recipes/shared/native/common/region_charge.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace shifter_native;
namespace shifter_native { RegionLedger::Id& current_region() noexcept { thread_local RegionLedger::Id id = 0; return id; } }

static void expect(bool value, const std::string& what) { if (!value) throw std::runtime_error(what); }
constexpr uint64_t kMib = 1 << 20;

struct Program {
    std::shared_ptr<ProgramBudget> budget = std::make_shared<ProgramBudget>();
    ChargeAccounts accounts;
    std::vector<MemoryRegion> regions;
    std::vector<RegionCharge> held;
    Program(const std::shared_ptr<SharedByteBudget>& card, uint64_t limit) {
        budget->limit = limit;
        accounts = {budget, card, card->regions, this};
        regions.emplace_back(card->regions, this, "experts", true);
        regions.emplace_back(card->regions, this, "index");
        regions.emplace_back(card->regions, this, "workspace");
    }
    [[nodiscard]] uint64_t bytes() const { uint64_t sum = 0; for (const auto& c : held) sum += c.bytes(); return sum; }
};

static void reconcile(const SharedByteBudget& card, const std::vector<Program*>& programs, const std::string& when) {
    uint64_t all = 0;
    for (const auto* p : programs) {
        const auto bytes = p->bytes();
        all += bytes;
        expect(p->budget->live == bytes && card.regions->held_by(p) == bytes, when + ": a program and its regions disagree");
        expect(!p->budget->limit || p->budget->live <= p->budget->limit, when + ": over the program's limit");
    }
    expect(card.used.load() == all && all <= card.limit.load() && !card.regions->unbalanced(), when + ": the card disagrees");
}

static void random_case(std::mt19937& rng, int steps) {
    const auto draw = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    const auto card = std::make_shared<SharedByteBudget>(uint64_t(draw(60, 200)) * kMib);
    Program a(card, uint64_t(draw(40, 200)) * kMib), b(card, draw(0, 1) ? 0 : uint64_t(draw(40, 200)) * kMib);
    const std::vector<Program*> both{&a, &b};
    a.regions[1].declare(uint64_t(draw(0, 12)) * kMib);
    b.regions[1].declare(uint64_t(draw(0, 12)) * kMib);
    for (int i = 0; i < steps; ++i) {
        auto& p = *both[draw(0, 1)];
        const auto action = draw(0, 9);
        if (action < 5) {
            const auto& region = p.regions[draw(0, 2)];
            const uint64_t bytes = uint64_t(draw(1, 25)) * kMib - draw(0, 1) * 4096, owed = region.row().owed(), room = p.accounts.room(region.id());
            const auto before = p.bytes();
            bool taken = true;
            try {
                RegionCharge charge(p.accounts, region.id(), bytes);
                if (action == 4) throw std::bad_alloc();                    // the driver refuses what the books allowed
                p.held.push_back(std::move(charge));
            } catch (const RegionShortfall& refused) {
                taken = false;
                expect(bytes > room && refused.missing == bytes - room, "refused with room for it");
            } catch (const std::bad_alloc&) { taken = false; }
            expect(p.bytes() == before + (taken ? bytes : 0), "a failed claim changed what was held");
            (void)owed;
        } else if (action < 7 && !p.held.empty()) {
            const auto at = draw(0, int(p.held.size()) - 1);
            p.held[at].release();
            p.held[at].release();                                           // cleanup is retried: one return
            p.held.erase(p.held.begin() + at);
        } else if (action == 7 && !p.held.empty()) {
            p.held[draw(0, int(p.held.size()) - 1)].move_to(p.regions[draw(0, 2)].id());
        } else if (action == 8) {                                           // a loan of the card to this program, and its return
            const auto loan = std::int64_t(draw(1, 10)) * std::int64_t(kMib);
            card->extend(loan);
            reconcile(*card, both, "with a loan");
            if (card->used.load() + loan <= card->limit.load()) card->extend(-loan);
        }
        reconcile(*card, both, "step " + std::to_string(i));
        // Whatever the other program did, a promise is still there to be taken.
        for (auto* q : both)
            if (const auto owed = q->regions[1].row().owed(); owed && q->accounts.own_left() >= owed && card->available() >= a.regions[1].row().owed() + b.regions[1].row().owed())
                expect(q->accounts.room(q->regions[1].id()) >= owed, "a promise was spent by somebody else");
    }
    a.held.clear(); b.held.clear();
    reconcile(*card, both, "teardown");
    expect(!card->used.load(), "bytes left on the books");
}

// The last bytes of a card, wanted by both programs at once: one gets them, and the other is refused with its own books intact.
static void race() {
    for (int round = 0; round < 300; ++round) {
        const auto card = std::make_shared<SharedByteBudget>(100 * kMib);
        Program a(card, 0), b(card, 0);
        a.regions[1].declare(10 * kMib);
        a.held.emplace_back(a.accounts, a.regions[0].id(), 60 * kMib);
        std::atomic<int> refused{0};
        const auto want = [&](Program& p) {
            try { p.held.emplace_back(p.accounts, p.regions[2].id(), 20 * kMib); } catch (const RegionShortfall&) { ++refused; }
        };
        std::thread one([&] { want(a); }), two([&] { want(b); });
        one.join(); two.join();
        expect(refused == 1, "the last bytes went to " + std::to_string(2 - refused) + " programs");
        reconcile(*card, {&a, &b}, "after the race");
        a.held.emplace_back(a.accounts, a.regions[1].id(), 10 * kMib);      // what it was promised is still there
        reconcile(*card, {&a, &b}, "after the promise");
    }
}

// A step that is short of memory gets what the program's caches can give, in their order, and never what is in use or promised.
static void short_step() {
    const auto card = std::make_shared<SharedByteBudget>(100 * kMib);
    ChargeAccounts accounts{std::make_shared<ProgramBudget>(), card, card->regions, &accounts};
    MemoryRegion fixed(card->regions, &accounts, "fixed"), step(card->regions, &accounts, "step");
    MemoryRegion idle(card->regions, &accounts, "idle", true, -1), kept(card->regions, &accounts, "kept", true);
    RegionCharge weights(accounts, fixed.id(), 50 * kMib), pool(accounts, idle.id(), 10 * kMib), session(accounts, kept.id(), 35 * kMib);
    bool busy = true; int asked = 0;
    idle.on_release([&](std::size_t) { pool.release(); });
    kept.on_release([&](std::size_t) { ++asked; if (!busy) session.release(); });
    expect(!make_room(accounts, step.id(), 5 * kMib) && pool.bytes() && !asked, "a cache gave way without need");
    expect(make_room(accounts, step.id(), 12 * kMib) && !pool.bytes() && !asked, "the idle buffers were enough");
    const auto refused = [&](std::uint64_t bytes) { try { make_room(accounts, step.id(), bytes); } catch (const RegionShortfall&) { return true; } return false; };
    expect(refused(20 * kMib) && session.bytes() && asked == 1, "memory in use was taken");
    expect(refused(60 * kMib) && asked == 1, "asked for what nobody can give");
    expect(!make_room(accounts, idle.id(), 20 * kMib) && asked == 1, "one cache pushed another out");
    busy = false;
    expect(make_room(accounts, step.id(), 20 * kMib) && !session.bytes(), "a kept cache did not give way");
    RegionCharge taken(accounts, step.id(), 20 * kMib);
}

int main(int argc, char** argv) try {
    short_step();
    std::mt19937 rng(argc > 1 ? std::atoi(argv[1]) : 1);
    for (int i = 0; i < 300; ++i) random_case(rng, argc > 2 ? std::atoi(argv[2]) : 60);
    race();
    std::puts("ok");
} catch (const std::exception& error) { std::printf("failed: %s\n", error.what()); return 1; }
