#include "shifter/native/host/host_spares.h"

#include <cstdio>
#include <cstdlib>

using shifter_native::HostSpares;

static void expect(bool good, const char* what) {
    if (!good) { std::printf("FAILED: %s\n", what); std::exit(1); }
}
static void settled(const HostSpares& spares, std::size_t bytes) {
    for (int i = 0; i < 5000 && spares.bytes() != bytes; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    expect(spares.bytes() == bytes, "the spares are prepared");
}

int main() {
    constexpr std::size_t large = std::size_t(8) << 20;
    HostSpares spares;
    expect(spares.take(100).size() == 100 && spares.take(0).empty(), "small buffers are made on the spot");
    expect(spares.take(large).size() == large, "none is prepared yet");
    spares.prepare(100);
    spares.prepare(large);
    settled(spares, 2 * large);
    const auto first = spares.take(large);
    expect(first.size() == large && spares.bytes() <= 2 * large, "a prepared one is handed out");
    spares.prepare(large);
    settled(spares, 2 * large);                     // the gap is filled
    spares.prepare(2 * large);                      // another size: the old ones go
    settled(spares, 4 * large);
    expect(spares.take(large).size() == large, "an old size is made on the spot");
    { HostSpares unused; }
    { HostSpares ends; ends.prepare(std::size_t(256) << 20); }      // destroyed while it prepares
    std::printf("OK\n");
}
