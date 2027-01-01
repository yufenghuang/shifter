#include "shifter/recipes/shared/native/common/cpu_decode.h"

#include <iostream>

using namespace shifter_native::cpu_decode;

int main() {
    const std::array<std::uint8_t, 16> weights{2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    const std::array<std::uint8_t, 4> scale{0, 0x3f, 0, 0x3f}; // 0.5 BF16
    const PackedMatrix gate{weights, scale, {}, {}, {}, 8, 2, 8, 2, 1, 8};
    const PackedMatrix down{weights, scale, {}, {}, {}, 2, 2, 2, 2, 1, 8};
    const std::array<float, 8> input{1, 2, 3, 4, 5, 6, 7, 8};
    std::array<float, 2> output{};
    std::array<float, 12> workspace{};
    expert_a16({gate, gate, down}, input, output, workspace);
    const float activation = round_bf16(round_bf16(2.0f / (1.0f + std::exp(-2.0f))) * 2.0f);
    if (output[0] != activation || output[1] != 0) return 1;

    std::array<float, 2> tile{-1.f, -1.f};
    detail::project_rows(gate, input, std::span(tile).first(1), 1, false);
    if (tile[0] != 0.f || tile[1] != -1.f) return 9;

    const std::array<std::uint8_t, 18> sq{0x8f};
    const std::array<std::uint8_t, 6> signed_fields{0x01, 0x11, 0x00};
    std::array<std::uint8_t, 1024> book{};
    book[4] = 6;
    book[5] = 7;
    float four[4]{};
    detail::expand_four(PackedMatrix{sq, scale, {}, {}, {}, 32, 1, 18, 2, 18, 4}, sq.data(), 0, four);
    if (four[0] != -2 || four[1] != -16) return 2;
    detail::expand_four(PackedMatrix{signed_fields, scale, {}, book, {}, 8, 1, 3, 2, 0, 12},
                        signed_fields.data(), 0, four);
    if (four[0] != -6 || four[1] != 7) return 3;
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    if (accelerated()) {
        // Validate the eight-lane batch against an independent scalar
        // wave reduction, including the last byte of a 17-bit block.
        for (unsigned bits : {4u, 14u, 17u}) {
            constexpr unsigned columns = 512;
            std::vector<uint8_t> bytes(columns / 32 * (bits == 4 ? 18 : bits)), codebook(4096);
            std::array<float, columns> x;
            for (unsigned i = 0; i < bytes.size(); ++i) bytes[i] = uint8_t(197*i+117);
            for (unsigned i = 0; i < codebook.size(); ++i) codebook[i] = uint8_t((131*i+9)%127);
            for (unsigned i = 0; i < columns; ++i) x[i] = (int(i % 53) - 26) / 37.f;
            const PackedMatrix m{bytes, scale, {}, codebook, codebook, columns, 1, bytes.size(), 2, 18, bits};
            m.validate();
            float wave[32]{};
            for (unsigned lane = 0; lane < 32; ++lane) {
                float acc[4]{};
                for (unsigned c = lane * 4; c < columns; c += 128) {
                    float decoded[4];
                    detail::expand_four(m, bytes.data(), c, decoded);
                    for (int j = 0; j < 4; ++j) acc[j] = std::fma(x[c+j], decoded[j], acc[j]);
                }
                wave[lane] = (acc[0] + acc[2]) + (acc[1] + acc[3]);
            }
            for (unsigned d = 1; d < 32; d *= 2)
                for (unsigned i = 0; i < 32; i += 2*d) wave[i] += wave[i+d];
            float actual{};
            detail::project_rows(m, x, {&actual, 1}, 0, true);
            if (actual != wave[0] * 0.5f) return 10;
        }
        const std::array<float, 8> activations{1, -2, 3, -4, 5, -6, 7, -8};
        std::array<std::uint8_t, 32> packed{};
        for (unsigned i = 0; i < packed.size(); ++i) packed[i] = (i * 59 + 177) % 256;
        for (unsigned i = 0; i < book.size(); ++i) book[i] = i % 127;
        for (const unsigned bits : {4u, 8u, 12u, 14u}) {
            const PackedMatrix matrix{packed, scale, {}, book, {}, 8, 1, packed.size(), 2, 18, bits};
            if (detail::packed_dot_scalar(matrix, packed.data(), activations) !=
                detail::packed_dot_avx2(matrix, packed.data(), activations)) return 8;
        }
    }
#endif

    ProtectedQuery query{};
    query.code[0] = 3;
    query.scale = 0.5f;
    query.correction = 0.25f;
    ProtectedKv first{}, second{};
    first.key[0] = 2;
    second.key[0] = -2;
    first.value.fill(9);
    second.value.fill(-7);
    first.key_scale = second.key_scale = 0x3c00; // 1 FP16
    first.value_scale = second.value_scale = 0x3800; // 0.5 FP16
    const std::array selected{SelectedKv{2, &first}, SelectedKv{4, &second}, SelectedKv{5, nullptr}};
    const auto all = qsa_protected(query, selected, 4);
    auto mixed = qsa_protected(query, std::span(selected).first(1), 4);
    mixed.merge(qsa_protected(query, std::span(selected).subspan(1), 4));
    mixed.merge({});
    std::array<float, 256> normalized{};
    mixed.normalize(normalized);
    const auto w = std::exp(-7.0f / 16.0f);
    const auto expected = (4.5f - w * 3.5f) / (1.0f + w);
    for (float value : normalized) if (std::abs(value - expected) > 1e-6f) return 4;
    if (all.sum != mixed.sum || all.maximum != mixed.maximum || all.values != mixed.values) return 5;
    AttentionPartial{}.normalize(normalized);
    for (float value : normalized) if (value != 0) return 6;
    std::array<std::uint8_t, 256> fp8_key{}, fp8_value{};
    std::array<float, 256> fp8_query{};
    fp8_key[0] = 0x40; // 2
    fp8_value[0] = 0xbc; // -1.5
    fp8_value[1] = 0x7e; // 448
    fp8_value[2] = 1; // smallest subnormal
    fp8_query[0] = 3;
    const std::array fp8{SelectedFp8Kv{0, fp8_key, fp8_value}};
    const auto fp8_result = qsa_fp8(fp8_query, fp8, 0, 0.0625f);
    fp8_result.normalize(normalized);
    if (fp8_result.maximum != 0.375f || normalized[0] != -1.5f ||
        normalized[1] != 448 || normalized[2] != 0.001953125f)
        return 7;
    std::cout << "CPU expert and protected QSA math passed (AVX2=" << accelerated() << ")\n";
}
