// The region ledger with a simulated card: random budgets, pages, orders and resizes. No GPU and no model.
//   region_ledger <seed> <cases>
#include "shifter/recipes/shared/native/common/region_ledger.h"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>

using namespace shifter_native;
namespace shifter_native { RegionLedger::Id& current_region() noexcept { thread_local RegionLedger::Id id = 0; return id; } }

static void expect(bool value, const std::string& what) { if (!value) throw std::runtime_error(what); }
constexpr std::size_t kPage = 2 << 20;

// What an allocator of a backend does: whole pages, the region's room, one charge.
struct Card {
    RegionLedger ledger;
    std::size_t limit = 0, used = 0;
    std::map<const void*, std::size_t> limits, uses;
    [[nodiscard]] std::pair<std::size_t, std::size_t> free(const void* owner) {
        return {limits[owner] - std::min(limits[owner], uses[owner]), limit - std::min(limit, used)};
    }
    static std::size_t pages(std::size_t bytes) { return (bytes + kPage - 1) / kPage * kPage; }
    bool take(RegionLedger::Id id, const void* owner, std::size_t bytes) {
        bytes = pages(bytes);
        const auto [own, card] = free(owner);
        if (bytes > ledger.room(id, owner, own, card)) return false;
        move(id, owner, std::int64_t(bytes));
        return true;
    }
    void move(RegionLedger::Id id, const void* owner, std::int64_t bytes) { used += bytes; uses[owner] += bytes; ledger.charge(id, bytes); }
};

struct Part { RegionLedger::Id id; const void* owner; bool elastic; };

static void random_case(std::mt19937& rng) {
    const auto draw = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    Card card;
    const int owners = draw(1, 2);
    int programs[2]{};
    std::vector<Part> parts;
    std::map<const void*, std::size_t> need;
    for (int p = 0; p < owners; ++p) {
        const void* owner = &programs[p];
        const auto headroom = kPage * draw(0, 20);
        card.ledger.set_headroom(owner, headroom);
        need[owner] = headroom;
        for (int r = 0, n = draw(2, 7); r < n; ++r) {
            const bool elastic = draw(0, 2) == 0;
            const auto id = card.ledger.open(owner, "part" + std::to_string(r), elastic, draw(0, 3));
            // Requirements in bytes; what they are in pages is what counts.
            const auto minimum = Card::pages(std::size_t(draw(0, 60)) * 777'777), peak = minimum + (elastic ? 0 : kPage * draw(0, 20));
            card.ledger.declare(id, minimum, peak);
            need[owner] += peak;
            if (elastic) card.ledger.on_release(id, [&card, id, owner](std::size_t bytes) {
                // A cache frees whole chunks of its own size and must not pass its minimum.
                const auto row = card.ledger.row(id);
                card.move(id, owner, -std::int64_t(std::min(Card::pages(bytes + kPage), row.held - row.minimum)));
            });
            parts.push_back({id, owner, elastic});
        }
    }
    std::size_t all = 0;
    const int slack = draw(-3, 40);
    bool feasible = true;
    for (auto& [owner, bytes] : need) { card.limits[owner] = bytes + kPage * draw(0, 30); all += bytes; }
    if (slack < 0) {                    // one owner a page or more short
        const void* poor = &programs[draw(0, owners - 1)];
        const auto cut = std::min(need[poor], kPage * std::size_t(-slack));
        card.limits[poor] = need[poor] - cut;
        feasible = !cut;
    }
    card.limit = all + kPage * std::size_t(std::max(slack, 0));
    bool found = true;
    for (int p = 0; p < owners; ++p) {
        const auto [own, left] = card.free(&programs[p]);
        found &= !card.ledger.shortfall(&programs[p], own, left);
    }
    expect(found == feasible, "an impossible placement was accepted or a possible one refused");
    if (!feasible) return;

    const auto check = [&](const char* when) {
        std::map<const void*, std::size_t> owed;
        std::size_t total = 0;
        for (const auto& row : card.ledger.rows()) { owed[row.owner] += row.owed(); total += row.owed(); }
        expect(card.used <= card.limit && total <= card.limit - card.used, std::string("promised bytes were taken ") + when);
        for (int p = 0; p < owners; ++p) {
            const auto [own, left] = card.free(&programs[p]);
            expect(owed[&programs[p]] <= own, std::string("bytes promised to a region of this program were taken ") + when);
            expect(!card.ledger.shortfall(&programs[p], own, left), std::string("a region cannot reach its peak any more ") + when);
        }
    };
    for (int step = 0; step < 120; ++step) {
        const auto& part = parts[std::size_t(draw(0, int(parts.size()) - 1))];
        const auto row = card.ledger.row(part.id);
        switch (draw(0, 6)) {
        case 6: {                       // a fixed allocation sized by what nobody else needs: it is there, and breaks no promise
            const auto [own, left] = card.free(part.owner);
            const auto most = card.ledger.uncommitted(0, part.owner, own, left);
            expect(card.ledger.attainable(0, part.owner, own, left) >= std::max<std::int64_t>(most, 0), "less is attainable than free");
            if (const auto bytes = most > 0 ? std::size_t(most) / kPage * kPage : 0) {
                expect(card.take(0, part.owner, bytes), "uncommitted memory was not there");
                check("after a fixed allocation");
                card.move(0, part.owner, -std::int64_t(bytes));
            }
            break;
        }
        case 0: case 1:                 // a cache takes whatever it can get, or a part of it
            if (part.elastic) {
                const auto [own, left] = card.free(part.owner);
                // Normally its grant, which leaves the headroom. One that takes more has to give it back when it is claimed.
                const auto room = (draw(0, 3) ? card.ledger.grant(part.id, part.owner, own, left)
                                              : card.ledger.room(part.id, part.owner, own, left)) / kPage * kPage;
                if (room) expect(card.take(part.id, part.owner, draw(0, 1) ? room : kPage), "room that was not there");
            }
            break;
        case 2: case 3:                 // mandatory growth up to the peak never fails, whatever the caches hold
            if (!part.elastic && row.held < row.peak) {
                const auto bytes = std::min(row.peak - row.held, kPage * std::size_t(draw(1, 25)));
                card.ledger.claim(part.id, part.owner, bytes, [&] { return card.free(part.owner); }, draw(0, 1));
                expect(card.take(part.id, part.owner, bytes), "a claim left no room");
            }
            break;
        case 4:                         // a region gives memory back, even below its minimum: nobody may take that
            if (row.held) card.move(part.id, part.owner, -std::int64_t(kPage * std::size_t(draw(1, int(row.held / kPage)))));
            break;
        case 5: {                       // code that knows of no region takes all it can get and gives it back
            const auto [own, left] = card.free(part.owner);
            const auto room = card.ledger.room(0, part.owner, own, left) / kPage * kPage;
            expect(!card.take(0, part.owner, room + kPage), "unclaimed memory took a promise");
            if (room && card.take(0, part.owner, room)) card.move(0, part.owner, -std::int64_t(room));
            break;
        }
        }
        check("in a step");
    }
}

static void fixed_cases() {
    int a = 0, b = 0;
    Card card;
    card.limit = card.limits[&a] = card.limits[&b] = 100 * kPage;
    auto& ledger = card.ledger;
    const auto experts = ledger.open(&a, "experts", true), kv = ledger.open(&a, "kv", true, 1), drafter = ledger.open(&a, "drafter");
    const auto other = ledger.open(&b, "experts", true);
    ledger.declare(experts, 10 * kPage);
    ledger.declare(kv, 4 * kPage);
    ledger.declare(drafter, 30 * kPage);
    ledger.declare(other, 6 * kPage);
    // Another program's minimum is as safe as one's own, and none of its memory is taken for a claim.
    expect(card.take(experts, &a, 60 * kPage) && !card.take(experts, &a, kPage), "a cache took what a later region needs");
    expect(card.take(drafter, &a, 30 * kPage), "the drafter found its memory gone");
    expect(card.take(other, &b, 6 * kPage) && card.take(kv, &a, 4 * kPage) && card.used == card.limit, "the card has room for all");
    int asked = 0;
    ledger.on_release(experts, [&](std::size_t bytes) { ++asked; card.move(experts, &a, -std::int64_t(Card::pages(bytes))); });
    ledger.on_release(kv, [&](std::size_t) { expect(false, "a region at its minimum was asked"); });
    const auto measure = [&] { return card.free(&a); };
    ledger.declare(drafter, 30 * kPage, 80 * kPage);
    expect(ledger.shortfall(&a, 0, 0) == 0, "the experts can give 50 pages");
    ledger.claim(drafter, &a, 50 * kPage, measure);
    expect(asked == 1 && card.take(drafter, &a, 50 * kPage) && ledger.row(experts).held == 10 * kPage, "a claim takes the caches to their minimum");
    bool refused = false;
    try { ledger.claim(drafter, &a, kPage, measure); }
    catch (const RegionShortfall& error) {
        refused = error.missing == kPage && std::string(error.what()).find("drafter") == 0;
    }
    expect(refused && asked == 1 && ledger.row(experts).held == 10 * kPage, "an impossible claim must say so and change nothing");
    // A region that passes its own minimum is a defect that surfaces at once.
    card.move(drafter, &a, -std::int64_t(50 * kPage));
    expect(card.take(experts, &a, 40 * kPage), "room");
    ledger.on_release(experts, [&](std::size_t) { card.move(experts, &a, -std::int64_t(45 * kPage)); });
    bool caught = false;
    try { ledger.claim(drafter, &a, 20 * kPage, measure); } catch (const std::logic_error&) { caught = true; }
    expect(caught, "a cache went below its minimum without notice");
    // Memory that nobody was charged for eats a promise: the next claim takes that from the caches too.
    Card tight;
    tight.limit = tight.limits[&a] = 50 * kPage;
    const auto cache = tight.ledger.open(&a, "cache", true), index = tight.ledger.open(&a, "index"), work = tight.ledger.open(&a, "work");
    tight.ledger.declare(cache, 5 * kPage);
    tight.ledger.declare(index, 10 * kPage);
    tight.ledger.declare(work, 0, 5 * kPage);
    tight.ledger.on_release(cache, [&](std::size_t bytes) { tight.move(cache, &a, -std::int64_t(Card::pages(bytes))); });
    expect(tight.take(cache, &a, 40 * kPage), "room");
    tight.used += 3 * kPage; tight.uses[&a] += 3 * kPage;               // a library
    expect(!tight.take(work, &a, kPage), "a promise in debt was taken");
    tight.ledger.claim(work, &a, 5 * kPage, [&] { return tight.free(&a); });
    expect(tight.take(work, &a, 5 * kPage) && tight.take(index, &a, 10 * kPage), "the debt was not paid");
    // A mandatory region that needs more than it declared is found.
    tight.ledger.declare(work, 0, 4 * kPage);
    expect(tight.ledger.row(work).undeclared() == kPage && !tight.ledger.row(index).undeclared(), "an incomplete declaration");
    // Its owner is gone: nothing is owed any more.
    ledger.declare(experts, 0);
    ledger.declare(other, 90 * kPage);
    ledger.close_owner(&b);
    const auto [own, left] = card.free(&a);
    expect(ledger.room(0, &a, own, left) == std::min(own, left), "a closed program still keeps memory");
}

// A split's drafter on a card that a stage fills: its reservation is kept for it, and counted once when it has taken it.
static void reservation_and_loan() {
    Card card;
    const int stage = 0, drafter = 0;
    card.limit = 80 * kPage;
    card.limits[&stage] = 60 * kPage;
    card.limits[&drafter] = 20 * kPage;
    const auto weights = card.ledger.open(&stage, "weights"), home = card.ledger.open(&drafter, "reservation");
    card.ledger.declare(home, 20 * kPage);
    expect(card.take(weights, &stage, 55 * kPage), "the stage's weights");
    expect(!card.take(0, &stage, 6 * kPage) && card.take(home, &drafter, 18 * kPage), "the reservation was not kept");
    expect(card.take(0, &stage, 5 * kPage), "a reservation that was taken counted twice");
    // The same with a loan: its bytes are the caches' to return, and no reason to refuse the other program.
    Card lent;
    lent.limit = 80 * kPage;
    lent.limits[&stage] = 60 * kPage;
    lent.limits[&drafter] = 30 * kPage;
    const auto cache = lent.ledger.open(&drafter, "experts", true), loan = lent.ledger.open(&drafter, "loan");
    lent.ledger.declare(cache, 10 * kPage);
    lent.ledger.declare_loan(loan, 10 * kPage);
    expect(lent.take(cache, &drafter, 20 * kPage) && lent.take(0, &stage, 60 * kPage), "a loan kept memory from another program");
    const auto [own, left] = lent.free(&drafter);
    expect(!lent.ledger.shortfall(&drafter, own, left), "the cache can return the loan");
    lent.ledger.declare(cache, 15 * kPage);
    expect(lent.ledger.shortfall(&drafter, own, left) == 5 * kPage, "a loan that cannot be returned");
}

int main(int argc, char** argv) try {
    {   // Bytes that come back without having been charged are an error, not a zero.
        RegionLedger ledger;
        const int program = 0;
        const auto id = ledger.open(&program, "experts", true);
        ledger.charge(id, 100);
        ledger.charge(id, -100);
        if (ledger.unbalanced() || ledger.held_by(&program)) return 1;
        ledger.charge(id, -1);
        if (ledger.unbalanced() != 1) return 1;
    }
    fixed_cases();
    reservation_and_loan();
    std::mt19937 rng(argc > 1 ? std::atoi(argv[1]) : 1);
    for (int i = 0, n = argc > 2 ? std::atoi(argv[2]) : 1000; i < n; ++i) random_case(rng);
    std::puts("ok");
} catch (const std::exception& error) { std::printf("failed: %s\n", error.what()); return 1; }
