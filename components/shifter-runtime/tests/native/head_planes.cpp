// The output head's bit planes (head_planes.cuh): every code comes back with its value, a tile keeps its bytes, and the top two bits lie in front.
#include "shifter/kernels/hip/linear/pquant/head_planes.cuh"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace shifter_native::ops::head_planes;
#define CHECK(x) do { if (!(x)) { std::printf("%d bits: %s\n", Bits, #x); std::exit(1); } } while (0)

template<int Bits> void check() {
    constexpr int Rows = 32, Stride = kWidth * Bits / 8, Lanes = 32, Half = 1 << (Bits - 1);
    std::mt19937 random(Bits);
    std::vector<std::uint8_t> rows(Rows * Stride), planes(Rows * Stride);
    std::vector<int> used(Rows * Stride / 16);
    for (auto& byte : rows) byte = random();
    static_assert(kTile<Bits> == 16 * Stride);
    const auto code = [&](int row, int column) {
        unsigned value = 0;
        for (int b = 0; b < Bits; ++b) { const int bit = column * Bits + b; value |= (rows[row * Stride + bit / 8] >> bit % 8 & 1u) << b; }
        return int(value ^ Half) - Half;
    };
    for (int tile = 0; tile < Rows / 16; ++tile)
        for (int unit = 0; unit < kUnits; ++unit)
            for (int lane = 0; lane < Lanes; ++lane) {
                alignas(16) unsigned row[4 * kBlocks<Bits>], words[4 * kBlocks<Bits>];
                const int column = unit * kUnitColumns + lane / 16 * kLaneColumns;
                __builtin_memcpy(row, rows.data() + (tile * 16 + lane % 16) * Stride + column * Bits / 8, sizeof row);
                split_lane<Bits>(row, words);
                for (int block = 0; block < kBlocks<Bits>; ++block) {
                    const auto* to = block_of<Bits>(planes.data(), tile, unit, lane, block);
                    const auto at = reinterpret_cast<const std::uint8_t*>(to) - planes.data();
                    CHECK(at >= 0 && at < std::int64_t(planes.size()) && at % 16 == 0 && !used[at / 16]++);
                    CHECK((block < 2) == (at % kTile<Bits> < 2 * kUnits * kBlock));
                    __builtin_memcpy(const_cast<Words*>(to), words + 4 * block, 16);
                }
            }
    for (int tile = 0; tile < Rows / 16; ++tile)
        for (int unit = 0; unit < kUnits; ++unit)
            for (int lane = 0; lane < Lanes; ++lane) {
                unsigned words[4 * kBlocks<Bits>];
                for (int block = 0; block < kBlocks<Bits>; ++block)
                    __builtin_memcpy(words + 4 * block, block_of<Bits>(planes.data(), tile, unit, lane, block), 16);
                for (int step = 0; step < kLaneColumns / 8; ++step) {
                    unsigned four[2];
                    eight_codes<Bits>(words, step, four[0], four[1]);
                    for (unsigned state = 0; state < (Bits == 6 ? 4u : 1u); ++state)
                        for (int part = 0; part < 2; ++part) {
                            float v[4];
                            four_floats<Bits>(four[part], state, v);
                            for (int i = 0; i < 4; ++i) {
                                const int q = code(tile * 16 + lane % 16, unit * kUnitColumns + lane / 16 * kLaneColumns + 8 * step + 4 * part + i);
                                CHECK(v[i] == float(Bits == 6 ? (2 * q + int(state & 1)) * (1 << (state >> 1)) : q));
                            }
                        }
                }
            }
    std::printf("%d bits: %d rows\n", Bits, Rows);
}

int main() { check<6>(); check<8>(); }
