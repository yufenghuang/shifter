#include "shifter/weights/native/encoded_slice.h"

#include "shifter/weights/native/reader.h"
#include "shifter/recipes/types/cuda/native/core/quant_library.h"

#include <algorithm>

namespace shifter_native::artifact {
namespace {
std::uint64_t columns(const WeightGeometry& g) { return g.shape.empty() ? 1 : g.shape.back(); }
} // namespace

EncodedTensor whole_tensor(const Reader& reader, ObjectHandle object) {
    const auto& g = reader.geometry(object);
    return {g, {{object, 0, 0, g.bytes}}, object};
}

EncodedTensor slice_tensor(const Reader& reader, std::span<const std::uint64_t> shape,
                           std::span<const MatrixSlice> slices) {
    if (slices.empty()) throw ArtifactError("encoded selection has no source slices");
    const auto& source = reader.geometry(slices.front().object);
    if(quant_library::is_type(source.format))throw ArtifactError("generic library tensors require shared-parent row views; encoded gather is unsupported");
    const auto format  = source.format;
    const auto layout  = source.layout;
    EncodedTensor out{weight_geometry(format, layout, shape), {}, {}};
    const auto& d = out.geometry;
    const auto dk = columns(d), dn = d.elements / dk;
    std::uint64_t covered = 0;
    for (std::size_t i = 0; i < slices.size(); ++i) {
        const auto& s = slices[i];
        const auto& g = reader.geometry(s.object);
        const auto sk = columns(g), sn = g.elements / sk;
        if (g.format != source.format ||
            g.layout != source.layout || !s.rows ||
            !s.columns || s.row > sn || s.rows > sn - s.row || s.column > sk ||
            s.columns > sk - s.column || s.destination_row > dn ||
            s.rows > dn - s.destination_row || s.destination_column > dk ||
            s.columns > dk - s.destination_column)
            throw ArtifactError("encoded selection exceeds its matrix or changes representation");
        for (std::size_t j = 0; j < i; ++j) {
            const auto& p = slices[j];
            if (s.destination_row < p.destination_row + p.rows &&
                p.destination_row < s.destination_row + s.rows &&
                s.destination_column < p.destination_column + p.columns &&
                p.destination_column < s.destination_column + s.columns)
                throw ArtifactError("encoded selection overlaps destination elements");
        }
        covered         = checked_add(covered, checked_mul(s.rows, s.columns, "selected elements"),
                                      "selected elements");
        const auto copy = [&](std::uint64_t source, std::uint64_t destination, std::uint64_t bytes,
                              std::uint64_t count, std::uint64_t source_stride,
                              std::uint64_t destination_stride) {
            if (!bytes || !count) return;
            if (source_stride == bytes && destination_stride == bytes) {
                bytes         = checked_mul(bytes, count, "encoded copy bytes");
                count         = 1;
                source_stride = destination_stride = 0;
            }
            out.copies.push_back(
                {s.object, source, destination, bytes, count, source_stride, destination_stride});
        };
        if (layout == QuantLayout::Contiguous) {
            const auto word = d.bytes / d.elements;
            copy((s.row * sk + s.column) * word,
                 (s.destination_row * dk + s.destination_column) * word, s.columns * word, s.rows,
                 sk * word, dk * word);
            continue;
        }
        if (layout == QuantLayout::PquantChannelM128 || layout == QuantLayout::PquantChannelM128H512 || layout == QuantLayout::PquantChannelM128A4AffineH512 || layout == QuantLayout::PquantChannelM128BalancedH512) {
            if (s.column || s.columns != sk || dk != sk || s.destination_column ||
                s.row % 128 || s.rows % 128 || s.destination_row % 128)
                throw ArtifactError("integer-channel assembly requires complete aligned row panels");
            copy(s.row*g.code_bytes_per_row,s.destination_row*d.code_bytes_per_row,
                 s.rows*g.code_bytes_per_row,1,0,0);
            if(g.high_bytes)
                copy(g.high_offset+s.row*g.high_bytes_per_row,
                     d.high_offset+s.destination_row*d.high_bytes_per_row,
                     s.rows*g.high_bytes_per_row,1,0,0);
            copy(g.scale_offset+s.row/128*g.scale_row_bytes,
                 d.scale_offset+s.destination_row/128*d.scale_row_bytes,
                 s.rows/128*g.scale_row_bytes,1,0,0);
            if(g.format==QType::PQ_INT4_G4_INT2_H512_BF16 || layout==QuantLayout::PquantChannelM128H512 || layout==QuantLayout::PquantChannelM128A4AffineH512 || layout==QuantLayout::PquantChannelM128BalancedH512) {
                if(i && slices[i].object!=slices.front().object)
                    throw ArtifactError("integer H512 assembly requires a shared sign domain");
                if(!i)copy(g.scale_offset+g.scale_bytes,d.scale_offset+d.scale_bytes,dk*2,1,0,0);
            }
            if (layout==QuantLayout::PquantChannelM128BalancedH512) {
                const auto gs=g.scale_offset+g.scale_bytes+sk*2, ds=d.scale_offset+d.scale_bytes+dk*2;
                copy(gs+s.row/128*sk*2,ds+s.destination_row/128*dk*2,s.rows/128*dk*2,1,0,0);
            }
            if(layout==QuantLayout::PquantChannelM128A4AffineH512) {
                const auto gs=g.scale_offset+g.scale_bytes+sk*2, ds=d.scale_offset+d.scale_bytes+dk*2;
                copy(gs+s.row*2,ds+s.destination_row*2,s.rows*2,1,0,0);
                copy(gs+g.shape[g.shape.size()-2]*2+s.row*2,ds+d.shape[d.shape.size()-2]*2+s.destination_row*2,s.rows*2,1,0,0);
            }
            continue;
        }
        const auto group = d.group_size;
        const bool full_columns =
            s.column == 0 && s.columns == sk && s.destination_column == 0 && dk == sk;
        const auto block_rows = d.scale_block_rows;
        if (s.row % block_rows || s.rows % block_rows || s.destination_row % block_rows ||
            (!full_columns &&
             (s.column % group || s.columns % group || s.destination_column % group)))
            throw ArtifactError("encoded selection splits a scale block");
        const auto groups = full_columns ? g.padded_columns / group : s.columns / group;
        const auto plane  = [&](std::uint64_t source_base, std::uint64_t destination_base,
                               std::uint64_t source_row, std::uint64_t destination_row) {
            const auto word = source_row / (g.padded_columns / group);
            copy(source_base + s.row * source_row + s.column / group * word,
                  destination_base + s.destination_row * destination_row +
                      s.destination_column / group * word,
                  groups * word, s.rows, source_row, destination_row);
        };
        plane(0, 0, g.code_bytes_per_row, d.code_bytes_per_row);
        if (g.high_bytes)
            plane(g.high_offset, d.high_offset, g.high_bytes_per_row, d.high_bytes_per_row);
        const auto scale_word = g.scale_row_bytes / (g.padded_columns / group);
        copy(g.scale_offset + s.row / block_rows * g.scale_row_bytes + s.column / group * scale_word,
             d.scale_offset + s.destination_row / block_rows * d.scale_row_bytes +
                 s.destination_column / group * scale_word,
             groups * scale_word, s.rows / block_rows, g.scale_row_bytes, d.scale_row_bytes);
    }
    if (covered != d.elements) throw ArtifactError("encoded selection does not cover destination");
    return out;
}

} // namespace shifter_native::artifact
