#pragma once

#include "shifter/native/include/shifter_native/ops/packed_row_encoding.h"
#include "shifter/native/include/shifter_native/dtype.h"

#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace shifter_native::packed_weights {

inline constexpr bool is_codebook(ops::PackedRowEncoding encoding) {
    return encoding == ops::PackedRowEncoding::SIQ300 || encoding == ops::PackedRowEncoding::SIQ350 ||
           encoding == ops::PackedRowEncoding::SIQ425;
}

inline constexpr std::int64_t packed_code_bytes(ops::PackedRowEncoding encoding, int width) {
    const auto bits = static_cast<int>(encoding);
    return is_codebook(encoding) ? std::int64_t(width / 4) * bits / 8 : std::int64_t(width) * bits / 8;
}

inline ops::PackedRowEncoding packed_row_encoding(std::string_view name) {
    if (name == "SQ4-G4A1S1") return ops::PackedRowEncoding::SQ4;
    if (name == "SQ5-G4A1S1") return ops::PackedRowEncoding::SQ5;
    if (name == "SQ6-G4A1S1") return ops::PackedRowEncoding::SQ6;
    if (name == "SQ8") return ops::PackedRowEncoding::SQ8;
    if (name == "SQ9") return ops::PackedRowEncoding::SQ9;
    if (name == "SIQ4.25") return ops::PackedRowEncoding::SIQ425;
    if (name == "SIQ3.00") return ops::PackedRowEncoding::SIQ300;
    if (name == "SIQ3.50") return ops::PackedRowEncoding::SIQ350;
    throw std::invalid_argument("unsupported packed bank codec: " + std::string(name));
}

// The row layout is independent of the container and model. The adapter owns
// reading field descriptors and data, including whether layout words are on-device.
template<class CheckField, class ReadLayout>
void validate_rows(ops::PackedRowEncoding encoding, int rows, int width, bool rotated,
                   CheckField check, ReadLayout read_layout) {
    check("co", DType::BF16, {rows});
    if (rotated) {
        check("signs", DType::I8, {width});
        if (width % 512) throw std::invalid_argument("unaligned H512 input");
    }
    if (is_codebook(encoding) &&
        (width % 32 || packed_code_bytes(encoding, width) > std::numeric_limits<int>::max() / rows))
        throw std::invalid_argument("invalid SIQ packed row geometry");
    if (encoding == ops::PackedRowEncoding::SIQ425) {
        check("fields", DType::U8, {int(packed_code_bytes(encoding, width) * rows)});
        check("book", DType::I8, {256, 2});
        check("book1", DType::I8, {512, 2});
        check("layout", DType::I32, {4});
        const auto layout = read_layout();
        if (layout[0] != 256 || layout[1] != 512 || layout[2] != 2 || layout[3] != 8)
            throw std::invalid_argument("unsupported SIQ4.25 field layout");
    } else if (is_codebook(encoding)) {
        // Magnitude books hold bytes in [0, 127]; the container adapter checks the values it reads.
        const int entries = 1 << (encoding == ops::PackedRowEncoding::SIQ300 ? 8 : 10);
        check("fields", DType::U8, {int(packed_code_bytes(encoding, width) * rows)});
        check("book", DType::I8, {entries, 4});
        check("layout", DType::I32, {4});
        const auto layout = read_layout();
        if (layout[0] != entries || layout[1] != 4 || layout[2] != 0 || layout[3] != 8)
            throw std::invalid_argument("unsupported SIQ magnitude-codebook field layout");
    } else {
        const int bits = static_cast<int>(encoding);
        check("q", DType::U8, {rows, int(std::int64_t(width) * bits / 8)});
        if (encoding == ops::PackedRowEncoding::SQ9 && width % 32) throw std::invalid_argument("unaligned SQ9 input");
        if (ops::grouped_encoding(encoding)) {
            if (width % 16) throw std::invalid_argument("unaligned SQ G4 input");
            // Device octet decode reads SQ5 rows as whole 32-bit words (5 * width / 8 bytes).
            if (bits == 5 && width % 32) throw std::invalid_argument("unaligned SQ5 input");
            check("r", DType::U8, {rows, width / 16});
        }
    }
}

} // namespace shifter_native::packed_weights
