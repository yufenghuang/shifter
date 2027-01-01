#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <exception>
#include <mutex>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

namespace shifter_native {

struct DownloadPart {
    const std::byte* from;          // device
    std::byte* to;                  // pageable host memory
    std::size_t bytes;
};

inline constexpr std::size_t kDownloadChunk = std::size_t(4) << 20;
inline constexpr std::size_t kDownloadAligned = 64;         // a card copies to an address off this grid at a fraction of its speed (B70: 0.4 GB/s)

// Device memory to pageable host memory at the speed of the link: the copies go through a ring of pinned chunks, which a few threads empty while the
// next ones fill. `Device` gives start(to, from, bytes) (queue one copy), mark(chunk) (an event behind the copies so far), wait(chunk) (until that event)
// and enter() (once on every thread that waits). `pinned` holds two or more chunks. Returns when every byte has arrived. After a failure it throws, but
// only once no queued copy can write to `pinned` or read the card any more: the caller may reuse or free both.
template <class Device>
void staged_download(std::span<const DownloadPart> parts, std::span<std::byte> pinned, Device& device, unsigned threads = 4) {
    const std::size_t ring = pinned.size() / kDownloadChunk;
    if (ring < 2) throw std::invalid_argument("a staged download needs two pinned chunks");
    struct Piece { DownloadPart part; std::size_t at; };
    std::vector<std::vector<Piece>> chunks;
    std::size_t room = 0;
    for (auto part : parts)
        while (part.bytes) {
            if (!room) { chunks.emplace_back(); room = kDownloadChunk; }
            const auto bytes = std::min(room, part.bytes);
            chunks.back().push_back({{part.from, part.to, bytes}, kDownloadChunk - room});
            part.from += bytes; part.to += bytes; part.bytes -= bytes;
            room = (room - bytes) / kDownloadAligned * kDownloadAligned;           // the next piece begins on the grid
        }
    if (chunks.empty()) return;
    std::atomic<std::size_t> issued{0}, next{0};
    std::vector<std::atomic<bool>> emptied(chunks.size());
    std::atomic<bool> failed{false};
    std::exception_ptr error;
    std::size_t started = 0;
    std::mutex guard;
    const auto fail = [&] {
        const std::lock_guard lock(guard);
        if (!error) error = std::current_exception();
        failed = true;
    };
    const auto empty = [&] {            // a failure still marks every chunk, so that nobody waits for it
        for (std::size_t c; (c = next.fetch_add(1)) < chunks.size();) {
            for (std::size_t seen; (seen = issued.load()) <= c;) issued.wait(seen);
            if (!failed) try {
                device.wait(c % ring);
                const auto* from = pinned.data() + c % ring * kDownloadChunk;
                for (const auto& piece : chunks[c]) std::memcpy(piece.part.to, from + piece.at, piece.part.bytes);
            } catch (...) { fail(); }
            emptied[c] = true;
            emptied[c].notify_all();
        }
    };
    {
        std::vector<std::jthread> workers;
        for (unsigned i = 1; i < std::min<std::size_t>(threads, chunks.size()); ++i)
            workers.emplace_back([&] { try { device.enter(); } catch (...) { fail(); } empty(); });
        for (std::size_t c = 0; c < chunks.size(); ++c) {
            if (c >= ring) {
                if (workers.empty()) throw std::logic_error("a staged download without workers");
                emptied[c - ring].wait(false);
            }
            if (!failed) try {
                started = c + 1;
                for (const auto& piece : chunks[c]) device.start(pinned.data() + c % ring * kDownloadChunk + piece.at, piece.part.from, piece.part.bytes);
                device.mark(c % ring);
            } catch (...) {
                fail();
                try { device.mark(c % ring); } catch (...) {}       // behind the pieces that were queued before the failure
            }
            issued = c + 1;
            issued.notify_all();
        }
        empty();
    }
    if (error) {
        // An event that cannot be waited for belongs to a card that has failed: its other waits are still made.
        for (std::size_t c = started - std::min(started, ring); c < started; ++c) try { device.wait(c % ring); } catch (...) {}
        std::rethrow_exception(error);
    }
}

}  // namespace shifter_native
