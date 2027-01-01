#pragma once
// Packed rows that project_wave32 decodes with a loop of their own instead of the general one, which reads any format field by field.
// Shared by the kernel and by the host, which reports the kernel that runs.
#include <cstdint>

namespace shifter_rows {

// SQ6 rows of 2,048 columns (an output head), any number of rows: 1,664 bytes in blocks of 32 codes. They stream at 560 GB/s.
constexpr bool sq6_2048(std::uint32_t bits, std::uint32_t columns, std::uint32_t row_stride, std::uint32_t block_stride, bool rotated) {
    return bits == 6 && columns == 2048 && row_stride == 1664 && block_stride == 26 && rotated;
}

}  // namespace shifter_rows
