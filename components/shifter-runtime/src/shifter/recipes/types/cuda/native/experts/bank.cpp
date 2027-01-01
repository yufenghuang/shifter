#include "shifter/recipes/types/cuda/native/experts/bank.h"

#include <memory>
#include <bit>
#include <stdexcept>

namespace shifter_native::cuda_experts {
namespace {

std::uint16_t bf16(float value) {
    auto word = std::bit_cast<std::uint32_t>(value);
    return std::uint16_t((word + 0x7fffU + ((word >> 16) & 1U)) >> 16);
}

template<int bits>
void unpack_host_groups(const std::uint8_t* base, const std::uint8_t* group, int width,
                        float scale, std::uint16_t* output) {
    // Read each aligned eight-weight field once. The packed G4 state
    // byte is shared by four groups, so two octets reuse the same load.
    constexpr unsigned mask = (1u << bits) - 1;
    constexpr int sign = 1 << (bits - 1);
    for (int col = 0; col < width; col += 16) {
        const unsigned states = group[col / 16];
        for (int octet = 0; octet < 2; ++octet) {
            const auto* field = base + (col / 8 + octet) * bits;
            std::uint64_t packed = 0;
            for (int i = 0; i < bits; ++i) packed |= std::uint64_t(field[i]) << (8 * i);
            for (int g = 0; g < 2; ++g) {
                const unsigned state = (states >> (4 * octet + 2 * g)) & 3;
                const int shift = 1 << (state >> 1);
                const int append = state & 1;
                for (int i = 0; i < 4; ++i) {
                    const int offset = 4 * g + i;
                    const int value = ((packed >> (bits * offset) & mask) ^ sign) - sign;
                    output[col + 8 * octet + offset] = bf16(float((2 * value + append) * shift) * scale);
                }
            }
        }
    }
}

} // namespace

const BankField& Bank::at(std::string_view name) const {
    const auto found = fields.find(name);
    if (found == fields.end()) throw std::invalid_argument("missing bank field " + std::string(name));
    return found->second;
}

ops::PackedRows Bank::packed_rows(bool use_slots) const {
    const auto field = [&](std::string_view name) -> const void* {
        const auto it = fields.find(name);
        return it == fields.end() ? nullptr : it->second.data();
    };
    const auto* codes = joined_codes ? joined_codes
        : static_cast<const std::uint8_t*>(field(!packed ? "weight" : ops::codebook_encoding(encoding) ? "fields" : "q"));
    return {codes,
            static_cast<const std::uint8_t*>(field("r")), field("co"),
            rotation_signs, static_cast<const std::int8_t*>(field("book")),
            static_cast<const std::int8_t*>(field("book1")), tile_columns, use_slots ? slots : nullptr};
}

void Bank::expect_row(int row) const {
    if (!row_file || row < 0 || row >= rows) return;
    const auto expect = [&](std::string_view plane, std::size_t bytes) {
        const auto unread = std::make_unique_for_overwrite<std::byte[]>(bytes);      // the callback takes offsets and sizes only
        at(plane).file_source.read(std::size_t(row) * bytes, std::span(unread.get(), bytes),
                                   [&](std::size_t offset, std::span<std::byte> part) { row_file->expect(offset, part.size()); });
    };
    expect("q", std::size_t(width) * int(encoding) / 8);
    if (ops::grouped_encoding(encoding)) expect("r", width / 16);
    expect("co", sizeof(std::uint16_t));
}

void Bank::host_row(int row, std::uint16_t* output) const {
    if (!host_resident || !packed || fields.contains("signs") || row < 0 || row >= rows ||
        ops::codebook_encoding(encoding))
        throw std::invalid_argument("unsupported host embedding row");
    const auto planes = packed_rows();
    const auto bits = static_cast<int>(encoding);
    const int bytes = width * bits / 8;
    thread_local std::vector<std::uint8_t> row_storage;
    const auto group_bytes = ops::grouped_encoding(encoding) ? width / 16 : 0;
    const std::uint8_t* base;
    const std::uint8_t* group;
    std::uint16_t scale_bits;
    if (row_file) {
        row_storage.resize(std::size_t(bytes) + group_bytes);
        const auto read = [&](std::string_view plane, std::span<std::byte> output) {
            at(plane).file_source.read(*row_file, std::size_t(row) * output.size(), output);
        };
        auto storage = std::as_writable_bytes(std::span(row_storage));
        read("q", storage.first(bytes));
        if (group_bytes) read("r", storage.subspan(bytes, group_bytes));
        read("co", std::as_writable_bytes(std::span(&scale_bits, 1)));
        base = row_storage.data();
        group = group_bytes ? base + bytes : nullptr;
    } else {
        base = planes.codes + std::size_t(row) * bytes;
        group = planes.groups ? planes.groups + std::size_t(row) * group_bytes : nullptr;
        scale_bits = static_cast<const std::uint16_t*>(planes.scales)[row];
    }
    const auto scale = std::bit_cast<float>(std::uint32_t(scale_bits) << 16);
    if (encoding == ops::PackedRowEncoding::SQ9) {
        for (int col = 0; col < width; ++col) {
            const auto* field = base + col / 8 * 9 + col % 8;
            const int value = (((field[0] | field[1] << 8) >> col % 8 & 511) ^ 256) - 256;
            output[col] = bf16(float(value) * scale);
        }
        return;
    }
    if (!group) {
        for (int col = 0; col < width; ++col)
            output[col] = bf16(float(reinterpret_cast<const std::int8_t*>(base)[col]) * scale);
        return;
    }
    switch (encoding) {
    case ops::PackedRowEncoding::SQ4: unpack_host_groups<4>(base, group, width, scale, output); break;
    case ops::PackedRowEncoding::SQ5: unpack_host_groups<5>(base, group, width, scale, output); break;
    case ops::PackedRowEncoding::SQ6: unpack_host_groups<6>(base, group, width, scale, output); break;
    default: throw std::invalid_argument("unsupported grouped host row");
    }
}

} // namespace shifter_native::cuda_experts
