#pragma once
// The rows the shared draft head screens on HIP (design.md 6.5; recipes/draft_head.py is the reference): the base vocabulary,
// one copy for all sequences, and every sequence's context rows. drafter.hip scores them, takes the best 32 and scores those exactly.
//
// The proxy has the tiles of the head's top planes (head_planes.cuh): 16 rows in eight units of 256 columns by two blocks, 512 bytes a row.
// A code c in 0..3 stands for (2 c - 3) / 2 steps and is stored as c - 2, so `middles` gives 32 (2 c - 3).
// Included by drafter.hip only.

constexpr int kProxyBlocks = 2 * head_planes::kUnits;     // blocks of a proxy tile

// The 64 columns of head row `row` that lane `lane` of a wave reads, as four times sixteen floats, without the row's gain.
template <int Bits>
__device__ __forceinline__ void head_columns(const std::uint8_t* codes, const std::uint8_t* groups, std::int64_t row, int lane, float (&v)[64]) {
    unsigned words[4 * head_planes::kBlocks<Bits>];
    constexpr int Twos = head_planes::kTwos<Bits>;
    const int later = lane % 2;
    const auto load = [&](int place, int block) {
        const head_planes::Words four = *head_planes::block_of<Bits>(codes, row / 16, lane / 4, int(row % 16) + lane / 2 % 2 * 16, block);
#pragma unroll
        for (int i = 0; i < 4; ++i) words[4 * place + i] = four[i];
    };
#pragma unroll
    for (int p = 0; p < Twos; ++p) load(2 * p, 2 * p + later);
#pragma unroll
    for (int p = 0; p < 2; ++p) load(2 * Twos + p, 2 * Twos + 2 * later + p);
    const unsigned states = Bits < 8 ? reinterpret_cast<const unsigned*>(groups + row * 128)[lane] : 0u;
#pragma unroll
    for (int g = 0; g < 16; ++g) {
        unsigned low, high;
        float four[4];
        head_planes::eight_codes<Bits>(words, g / 2, low, high);
        head_planes::four_floats<Bits>(g % 2 ? high : low, states >> 2 * g & 3u, four);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[4 * g + i] = four[i];
    }
}

// The proxy of head row ids[i] at row i of `to`, as draft_head.proxy_rows defines it: sixteen rows a block, a wave each. `Update`: rows that hold
// their token already stay. A row without a token (negative) gets a negative gain, and `propose` gives it no score.
template <int Bits, bool Update>
__global__ __launch_bounds__(512) void pack_proxy(const std::uint8_t* codes, const std::uint8_t* groups, const Half* gains, const std::int32_t* ids,
                                                  DraftRows to, R4dTail) {
    r4d_chain_wait();
    const int lane = lane_of(), place = blockIdx.x * 16 + wave_of(), id = ids[place];
    if (!Update || to.ids[place] != id) {
        float gain = -1.0f;
        if (id >= 0) {
            float v[64], square = 0, product = 0;
            head_columns<Bits>(codes, groups, id, lane, v);
#pragma unroll
            for (int i = 0; i < 64; ++i) square = fmaf(v[i], v[i], square);
            square = r4d_wave_sum(square);
            const float step = sqrtf(square * (1.0f / H)), inverse = step > 0 ? 1.0f / step : 1.0f;
            head_planes::Words words{};
#pragma unroll
            for (int c = 0; c < 64; ++c) {
                const int level = min(3, max(0, int(floorf(v[c] * inverse)) + 2)), e = c % 8;
                words[c / 16] |= unsigned((level + 2) & 3) << (8 * (e % 4) + 2 * (e / 4) + 4 * (c / 8 % 2));
                product = fmaf(v[c], float(level) - 1.5f, product);
            }
            product = r4d_wave_sum(product) * step;
            auto* tile = to.planes + std::int64_t(place / 16) * kProxyBlocks * head_planes::kBlock;
            *reinterpret_cast<head_planes::Words*>(tile + (lane / 4 * 2 + lane % 2) * head_planes::kBlock + (place % 16 + lane / 2 % 2 * 16) * 16) = words;
            gain = step * (product > 0 ? sqrtf(square / product) : 1.0f) * bf(gains[id]) * (1.0f / 64.0f);
        }
        if (!lane) { to.gains[place] = gain; to.ids[place] = id; }
    }
    r4d_chain_done();
}
