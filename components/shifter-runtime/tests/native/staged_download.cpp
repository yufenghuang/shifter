#include "shifter/native/host/host_bytes.h"
#include "shifter/native/host/staged_download.h"
#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <random>
using namespace shifter_native;
struct Fake {
    int fail_wait = -1, fail_start = -1, starts = 0; std::atomic<int> waits{0}, entered{0};
    void enter() { ++entered; }
    void start(std::byte* to, const std::byte* from, std::size_t n) { if (starts++ == fail_start) throw std::runtime_error("start"); std::memcpy(to, from, n); }
    void mark(std::size_t) {}
    void wait(std::size_t) { if (waits++ == fail_wait) throw std::runtime_error("wait"); }
};
// A card that copies late: nothing has moved before somebody waits for it. What is still queued when the call ends would write into freed memory.
struct Late {
    struct Copy { std::byte* to; const std::byte* from; std::size_t n; };
    int fail_wait = -1, fail_start = -1, starts = 0, waits = 0;
    std::mutex guard; std::vector<Copy> queue; std::size_t done = 0; std::array<std::size_t, 8> marks{};
    void enter() {}
    void start(std::byte* to, const std::byte* from, std::size_t n) { const std::lock_guard lock(guard); if (starts++ == fail_start) throw std::runtime_error("start"); queue.push_back({to, from, n}); }
    void mark(std::size_t c) { const std::lock_guard lock(guard); marks[c] = queue.size(); }
    void wait(std::size_t c) {
        const std::lock_guard lock(guard);
        if (waits++ == fail_wait) throw std::runtime_error("wait");
        for (; done < marks[c]; ++done) std::memcpy(queue[done].to, queue[done].from, queue[done].n);
    }
};
// The ring of pinned chunks that empties device memory into pageable memory: every byte arrives, and a copy or a wait that fails ends it.
int main() {
    std::mt19937 rng(3); std::vector<std::byte> pinned(8 * kDownloadChunk), source(70 << 20);
    for (std::size_t i = 0; i < source.size(); i += 7) source[i] = std::byte(rng());
    for (int round = 0; round < 12; ++round) {
        std::vector<HostBytes> out; std::vector<DownloadPart> parts; std::size_t at = 0;
        out.reserve(4000);
        while (at < source.size() && out.size() < 4000) {
            std::size_t n = std::min<std::size_t>(source.size() - at, round % 3 == 0 ? 60 << 20 : rng() % (round % 3 == 1 ? 700000 : 9000000));
            out.emplace_back(n); parts.push_back({source.data() + at, out.back().data(), n}); at += n;
        }
        const auto span = std::span(pinned).first((round % 2 ? 2 : 8) * kDownloadChunk);
        Fake good; auto t = std::chrono::steady_clock::now(); staged_download(parts, span, good);
        printf("%zu parts %.1f ms\n", parts.size(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
        for (std::size_t i = 0; i < parts.size(); ++i) assert(!std::memcmp(parts[i].from, out[i].data(), parts[i].bytes));
        for (int k = 0; k < 6; ++k) for (bool wait : {false, true}) { Fake bad; (wait ? bad.fail_wait : bad.fail_start) = k; bool thrown = false; try { staged_download(parts, span, bad); } catch (const std::runtime_error&) { thrown = true; } assert(thrown || k >= int(parts.size())); }
    }
    {
        std::vector<HostBytes> out; std::vector<DownloadPart> parts;
        for (int i = 0; i < 40; ++i) { out.emplace_back(std::size_t(1500000)); }
        for (int i = 0; i < 40; ++i) parts.push_back({source.data() + i * 1500000, out[i].data(), 1500000});
        Late good; staged_download(parts, pinned, good);
        for (const auto& part : parts) assert(!std::memcmp(part.from, part.to, part.bytes));
        for (int k = 0; k < 30; ++k) for (bool wait : {false, true}) {
            Late bad; (wait ? bad.fail_wait : bad.fail_start) = k; bool thrown = false;
            try { staged_download(parts, pinned, bad); } catch (const std::runtime_error&) { thrown = true; }
            if (thrown && bad.done != bad.queue.size()) { printf("%zu copies still under way after a failure\n", bad.queue.size() - bad.done); return 1; }
        }
    }
    std::vector<DownloadPart> none; Fake f; staged_download(none, pinned, f);
    HostBytes a(5), b(5); std::memset(a.data(), 1, 5); std::memset(b.data(), 1, 5); assert(a == b); b.data()[4] = std::byte(2); assert(!(a == b)); a = std::move(b); assert(a.size() == 5);
    puts("OK");
}
