// Checks the host store against a file: repack reads exactly the experts that gained a place, and an expert without
// a place reads from the file. The stride is not a multiple of 4096, so the direct path must align.
#include "shifter/recipes/shared/native/common/expert_tier.h"
#include "shifter/recipes/shared/native/common/miss_assignment.h"
#include "shifter/recipes/shared/native/common/host_store.h"

#include <cstdio>
#include <fstream>
#include <vector>

using namespace shifter_native::host;

int main(int argc, char** argv) {
    constexpr int experts = 16, places = 6;
    constexpr std::uint64_t stride = 5000;
    const std::string path = argc > 1 ? argv[1] : "host-store-test.bin";
    {
        std::ofstream out(path, std::ios::binary);
        std::vector<char> bytes(8192 + 2 * experts * stride);
        for (std::size_t i = 0; i < bytes.size(); ++i) bytes[i] = char((i * 31 + (i >> 8)) & 0xff);
        out.write(bytes.data(), std::streamsize(bytes.size()));
    }
    FileReader file;
    file.open(path, 4);
    constexpr unsigned blocks = 6, per_chunk = 4;
    constexpr std::uint64_t block_bytes = 2 * stride + 128;
    std::vector<std::byte> chunk0(per_chunk * block_bytes), chunk1(2 * block_bytes);
    ExpertStore store;
    store.configure(&file, 2, experts, block_bytes, per_chunk);
    store.add_layer(0, {{0, stride, 8192}, {stride + 64, stride, 8192 + experts * stride}});
    store.add_layer(1, {{0, stride, 8192}});
    store.set_memory({chunk0.data(), chunk1.data()}, blocks);
    const auto expect = [&](std::uint64_t at, const std::byte* got) {
        std::vector<std::byte> ref(stride);
        std::ifstream in(path, std::ios::binary);
        in.seekg(std::streamoff(at));
        in.read(reinterpret_cast<char*>(ref.data()), std::streamsize(stride));
        return std::equal(ref.begin(), ref.end(), got);
    };
    int failures = 0;
    const auto fail = [&](const char* what, int value) { std::printf("%s %d\n", what, value); ++failures; };
    auto read = store.repack({{1, 3, 5, 7}, {2, 4}});
    if (read != 4 * 2 * stride + 2 * stride) fail("first repack read", int(read));
    for (int e : {1, 3, 5, 7}) {
        if (!store.in_ram(0, e) || !expect(8192 + e * stride, store.pointer(0, 0, e))) fail("layer 0 plane 0 expert", e);
        if (!expect(8192 + experts * stride + e * stride, store.pointer(0, 1, e))) fail("layer 0 plane 1 expert", e);
    }
    for (int e : {2, 4}) if (!expect(8192 + e * stride, store.pointer(1, 0, e))) fail("layer 1 expert", e);
    if (store.location(0, 0, 7).chunk != 1 && store.location(1, 0, 4).chunk != 1) fail("no block in the second chunk", 0);
    read = store.repack({{1, 3, 6, 7}, {2, 9}});          // 5 and 4 leave; 6 and 9 arrive
    if (read != 3 * stride) fail("second repack read", int(read));
    if (store.in_ram(0, 5) || store.in_ram(1, 4)) fail("stale blocks", 0);
    for (int e : {1, 3, 6, 7}) if (!expect(8192 + e * stride, store.pointer(0, 0, e))) fail("after repack expert", e);
    if (!expect(8192 + 9 * stride, store.pointer(1, 0, 9))) fail("layer 1 expert 9", 0);
    std::vector<std::byte> out(stride);
    store.read_plane(0, 0, 15, out.data());
    if (!expect(8192 + 15 * stride, out.data())) fail("file read", 15);
    {   // the miss rule from the calibration record: AMD (300 us/route, 117 us/expert, 8 lanes), Intel (440, 233)
        shifter_native::assignment::MissRule amd, intel;
        amd.configure({117, 300, 8, 0}, 8);
        intel.configure({233, 440, 8, 0}, 8);
        const auto amd_min = cpu_min_misses(amd.cost), intel_min = cpu_min_misses(intel.cost);
        if (amd_min != 3 || intel_min != 2) fail("miss threshold", int(amd_min * 10 + intel_min));
        if ((amd.decode_visits & 0b1100u) != 0b1000u || (intel.decode_visits & 0b0110u) != 0b0100u)
            fail("decode CPU visits", 0);
        std::array<bool, 256> cpu{};
        const std::uint32_t selected[8] = {9, 4, 7, 1, 2, 3, 5, 6};
        const auto given = amd.choose_cpu_experts(std::span<const std::uint32_t>(selected), 0b00011111, cpu);
        if (given != 3 || !cpu[1] || !cpu[2] || !cpu[4] || cpu[7] || cpu[9]) fail("lowest ids go to the CPU", int(given));
        // the tier's pool size, place table and gather rule
        ExpertTier tier;
        tier.configure(path, {11, 22}, {{100, 101}, {102}}, experts, 300ull << 20, 2, 2ull << 30,
                       [&](std::size_t item) { return ExpertTier::PlaneInfo{experts * stride, 8192 + std::min<std::uint64_t>(item - 100, 1) * experts * stride}; });
        if (tier.block_bytes != 2 * 5120) fail("block bytes", int(tier.block_bytes));
        if (tier.blocks() != (44ull << 20) / tier.block_bytes || !tier.limited()) fail("pool blocks", int(tier.blocks()));
        std::vector<std::byte> memory(std::size_t(tier.blocks()) * tier.block_bytes);
        tier.pool().set_memory({memory.data()}, tier.blocks());
        struct Plan {
            std::vector<std::vector<int>> plan_ram(std::uint64_t, std::uint64_t) { return {{1, 2}, {3}}; }
            int capacity(std::size_t) { return 14; }
        } plan;
        tier.fill(plan);
        unsigned place[experts];
        tier.place_table(0, place, experts);
        if (place[1] == ~0u || place[2] == ~0u || place[3] != ~0u || tier.pool().block(1, 3) < 0 || !tier.gather_ok) fail("tier fill", int(place[1]));
        if (tier.plane_of(102).layer != 1 || tier.layer_of(22) != 1) fail("tier map", 0);
    }
    std::printf(failures ? "FAILED %d\n" : "host store ok (direct=%d)\n", failures ? failures : int(file.direct()));
    return failures ? 1 : 0;
}
