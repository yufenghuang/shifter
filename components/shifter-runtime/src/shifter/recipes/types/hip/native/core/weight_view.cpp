#include "hip/hip_runtime.h"
#include "shifter/recipes/types/hip/native/core/weight_view.h"
#include "shifter/recipes/types/hip/native/core/quant_library.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace shifter_native {
namespace {

std::uint64_t add(std::uint64_t a, std::uint64_t b) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) {
        throw std::overflow_error("weight geometry addition overflows u64");
    }
    return a + b;
}

std::uint64_t mul(std::uint64_t a, std::uint64_t b) {
    if (a && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw std::overflow_error("weight geometry multiplication overflows u64");
    }
    return a * b;
}

std::uint64_t aligned(std::uint64_t n, std::uint64_t alignment) {
    return add(n, alignment - 1) / alignment * alignment;
}

std::int32_t dimension(std::uint64_t n) {
    if (!n || n > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument("weight dimension is outside the native i32 domain");
    }
    return static_cast<std::int32_t>(n);
}

std::uint64_t word_bytes(QType format) {
    switch (format) {
    case QType::BF16:
        return 2;
    case QType::FP32:
    case QType::INT32:
        return 4;
    default:
        throw std::invalid_argument("direct weight requires BF16, FP32 or INT32");
    }
}

DType direct_dtype(QType format) {
    switch (format) {
    case QType::BF16:
        return DType::BF16;
    case QType::FP32:
        return DType::FP32;
    case QType::INT32:
        return DType::I32;
    default:
        throw std::invalid_argument("quantized weight cannot be bound as a direct tensor");
    }
}

void validate_region(const WeightRegion& region) {
    if (!region.parent || region.begin >= region.end ||
        region.end > region.parent->geometry.elements) {
        throw std::invalid_argument("weight region exceeds its parent element domain");
    }
}

} // namespace

std::uint64_t weight_element_count(std::span<const std::uint64_t> shape) {
    if (shape.size() > 16) { throw std::invalid_argument("weight rank exceeds 16"); }
    std::uint64_t count = 1;
    for (const auto dim : shape) {
        if (!dim) { throw std::invalid_argument("weight dimensions must be positive"); }
        count = mul(count, dim);
    }
    return count;
}

WeightGeometry weight_geometry(QType format, QuantLayout layout,
                               std::span<const std::uint64_t> shape) {
    return weight_geometry(format, layout, shape, 0);
}

WeightGeometry weight_geometry(QType format, QuantLayout layout,
                               std::span<const std::uint64_t> shape, std::uint64_t encoded_bytes) {
    WeightGeometry out;
    out.format = format;
    out.layout = layout;
    out.shape.assign(shape.begin(), shape.end());
    out.elements = weight_element_count(shape);
    if (layout == QuantLayout::Contiguous) {
        out.bytes = out.code_bytes = mul(out.elements, word_bytes(format));
        if (shape.size() >= 2) {
            out.padded_columns     = shape.back();
            out.code_bytes_per_row = mul(shape.back(), word_bytes(format));
        }
        return out;
    }
    if (shape.size() != 2) {
        throw std::invalid_argument("quantized weight rank differs from its layout");
    }
    const auto n       = shape[0];
    const auto k       = shape[1];
    out.padded_columns = k;
    if (layout == QuantLayout::ShifterLibrary || layout == QuantLayout::ShifterLibraryH512) {
        if(!quant_library::is_type(format)||n%128||k%512)throw std::invalid_argument("generic projection requires M128/K512 alignment");
        auto descriptor=quant_library::info(format);
        size_t bytes=0;
        if(quant_library::api().packed_size(quant_library::codec(format),n,k,&bytes)!=SHQ_OK)throw std::invalid_argument("generic packed geometry unsupported");
        out.code_bytes=bytes;out.code_bytes_per_row=bytes/n;
        out.group_size=descriptor.group_size;out.scale_block_rows=128;
        out.scale_offset=aligned(add(sizeof(quant_library::Header),bytes),256);
        out.scale_row_bytes=mul(add(128,k),2);out.scale_bytes=mul(n/128,out.scale_row_bytes);
        out.bytes=add(add(out.scale_offset,out.scale_bytes),mul(n/128,4));
        if(layout==QuantLayout::ShifterLibraryH512)out.bytes=add(out.bytes,mul(k,2));
        return out;
    }
    if (packed_balanced_layout(layout)) {
        if (format != QType::PQ_INT8_CHANNEL_BF16 || n % 128 || k % 512)
            throw std::invalid_argument("packed balanced layout requires M128/K512 channel panels");
        const auto panels = n / 128;
        out.group_size = k;
        out.scale_block_rows = 128;
        out.scale_row_bytes = mul(add(128, k), 2);
        out.scale_bytes = mul(panels, out.scale_row_bytes);
        const auto companions = add(add(out.scale_bytes, mul(add(1, panels), mul(k, 2))), mul(panels, 4));
        if (encoded_bytes <= companions)
            throw std::invalid_argument("missing packed balanced code planes");
        out.code_bytes = encoded_bytes - companions;
        const auto minimum = mul(out.elements / 32, 10);
        if (out.code_bytes < minimum || out.code_bytes >= out.elements ||
            out.code_bytes >= (std::uint64_t{1} << 30) ||
            out.code_bytes % 256)
            throw std::invalid_argument("invalid packed balanced code extent");
        out.scale_offset = out.code_bytes;
        out.bytes = encoded_bytes;
        return out;
    }
    if (shi4_scale_domains(layout) || layout == QuantLayout::PquantChannelM128 || layout == QuantLayout::PquantChannelM128H512 || layout == QuantLayout::PquantChannelM128A4AffineH512 || layout == QuantLayout::PquantChannelM128BalancedH512) {
        const bool compact = format == QType::PQ_INT4_G4_INT2_H512_BF16;
        const int shifted_bits = (format == QType::PQ_INT4_G8_INT4_BF16 || format == QType::PQ_INT4_G8_INT2_BF16 || format == QType::PQ_INT4_G8_A1S1_BF16 || format == QType::PQ_INT4_G16_A2S2_MSB_BF16) ? 4 :
                                 (format == QType::PQ_INT5_G8_INT2_BF16 || format == QType::PQ_INT5_G8_A1S1_BF16 || format == QType::PQ_INT5_G16_A2S2_MSB_BF16) ? 5 :
                                 (format == QType::PQ_INT6_G8_INT2_BF16 || format == QType::PQ_INT6_G8_A1S1_BF16) ? 6 : 0;
        if ((!compact && !shifted_bits && format != QType::PQ_INT8_CHANNEL_BF16) || n % 128 || k % 512)
            throw std::invalid_argument("Pquant panel format requires N%128=0, K%512=0");
        out.group_size = compact ? 4 : (format==QType::PQ_INT4_G16_A2S2_MSB_BF16 || format==QType::PQ_INT5_G16_A2S2_MSB_BF16) ? 16 : shifted_bits ? 8 : k;
        out.code_bytes_per_row = compact ? k/2 : shifted_bits ? k*shifted_bits/8 : k;
        out.high_bytes_per_row = compact || format==QType::PQ_INT4_G8_INT4_BF16 ? k/16 : shifted_bits ? k/32 : 0;
        out.code_bytes = mul(n, out.code_bytes_per_row);
        out.high_offset = aligned(out.code_bytes, 256);
        out.high_bytes = mul(n, out.high_bytes_per_row);
        out.scale_offset = add(out.high_offset, aligned(out.high_bytes, 256));
        out.scale_block_rows = 128;
        out.scale_row_bytes = shi4_scale_domains(layout) ? 256 : mul(add(128,k), 2);
        out.scale_bytes = mul(n/128, out.scale_row_bytes);
        out.bytes = add(out.scale_offset, out.scale_bytes);
        if (const int domains=shi4_scale_domains(layout)) {
            if(format!=QType::PQ_INT4_G8_INT4_BF16 || shape.size()!=2 || n%(128*domains))throw std::invalid_argument("invalid compact balanced SHI4 geometry");
            out.bytes=add(out.bytes,mul(2*k,1+2*domains));
        }

        if (layout == QuantLayout::PquantChannelM128A4AffineH512 && format != QType::PQ_INT4_G8_INT2_BF16 && format != QType::PQ_INT4_G8_INT4_BF16)
            throw std::invalid_argument("double-S4 affine layout requires additive Q4 G8");
        if (compact || layout == QuantLayout::PquantChannelM128H512 || layout == QuantLayout::PquantChannelM128A4AffineH512 || layout == QuantLayout::PquantChannelM128BalancedH512) out.bytes = add(out.bytes, mul(k,2));
        if (layout == QuantLayout::PquantChannelM128BalancedH512) {
            if (format != QType::PQ_INT8_CHANNEL_BF16)
                throw std::invalid_argument("balanced H512 requires expanded channel INT8");
            out.bytes = add(out.bytes, mul(n/128, mul(k,2)));
        }
        if (layout == QuantLayout::PquantChannelM128A4AffineH512) out.bytes = add(out.bytes, mul(n,4)); // exact H512 sign words
        return out;
    }
    throw std::invalid_argument("unknown quantized weight layout");
}

WeightRegion contiguous_weight_region(const WeightView& view) {
    if (view.parts.empty()) { throw std::invalid_argument("weight view has no regions"); }
    WeightRegion merged = view.parts.front();
    validate_region(merged);
    for (std::size_t i = 1; i < view.parts.size(); ++i) {
        const auto& next = view.parts[i];
        validate_region(next);
        if (next.parent != merged.parent || next.begin != merged.end) {
            throw std::invalid_argument("native input requires one contiguous parent region");
        }
        merged.end = next.end;
    }
    if (merged.end - merged.begin != weight_element_count(view.shape)) {
        throw std::invalid_argument("weight view shape differs from its regions");
    }
    return merged;
}

bool is_complete_weight(const WeightView& view) {
    if (view.parts.empty()) { return false; }
    const auto* parent = view.parts.front().parent;
    if (!parent || view.shape != parent->geometry.shape) { return false; }
    std::uint64_t end = 0;
    for (const auto& part : view.parts) {
        if (part.parent != parent || part.begin != end || part.end <= part.begin) { return false; }
        end = part.end;
    }
    return end == parent->geometry.elements;
}

WeightRowPlanes weight_row_planes(const WeightRegion& region) {
    validate_region(region);
    const auto& parent = *region.parent;
    const auto& g      = parent.geometry;
    if (!parent.data || g.shape.size() < 2 || region.begin % g.shape.back() ||
        region.end % g.shape.back()) {
        throw std::invalid_argument("row view requires resident complete logical rows");
    }
    WeightRowPlanes out;
    out.device           = parent.device;
    out.row_begin        = region.begin / g.shape.back();
    out.row_count        = (region.end - region.begin) / g.shape.back();
    out.code_row_bytes   = g.code_bytes_per_row;
    out.high_row_bytes   = g.high_bytes_per_row;
    out.scale_row_bytes  = g.scale_row_bytes;
    out.scale_block_rows = g.scale_block_rows;
    out.codes            = parent.data + out.row_begin * out.code_row_bytes;
    if (g.high_bytes) {
        out.high = parent.data + g.high_offset + out.row_begin * out.high_row_bytes;
    }
    if (g.scale_bytes) {
        out.scales = parent.data + g.scale_offset +
                     out.row_begin / out.scale_block_rows * out.scale_row_bytes;
    }
    return out;
}

Tensor weight_tensor(const WeightView& view, std::initializer_list<std::int32_t> internal_shape) {
    const auto region = contiguous_weight_region(view);
    const auto& g     = region.parent->geometry;
    if (g.layout != QuantLayout::Contiguous || !region.parent->data) {
        throw std::invalid_argument("direct tensor requires a resident contiguous weight");
    }
    const auto offset = mul(region.begin, word_bytes(g.format));
    Tensor out(const_cast<std::byte*>(region.parent->data + offset), region.parent->device,
               direct_dtype(g.format), internal_shape);
    if (static_cast<std::uint64_t>(out.numel()) != region.end - region.begin) {
        throw std::invalid_argument("native tensor shape differs from its logical weight");
    }
    return out;
}

Weight native_weight(const WeightView& view) {
    const auto region = contiguous_weight_region(view);
    const auto& g     = region.parent->geometry;
    if (view.shape.size() != 2 || !region.parent->data) {
        throw std::invalid_argument("native Weight requires a resident logical matrix");
    }
    Weight out;
    out.device           = region.parent->device;
    out.payload          = region.parent->data;
    out.payload_bytes    = g.bytes;
    out.high_plane_bytes = g.high_bytes;
    out.qtype            = g.format;
    out.layout           = (shi4_scale_domains(g.layout) || g.layout == QuantLayout::PquantChannelM128H512 || g.layout == QuantLayout::PquantChannelM128A4AffineH512 || g.layout == QuantLayout::PquantChannelM128BalancedH512) ? QuantLayout::PquantChannelM128 : g.layout;
    if (g.layout == QuantLayout::PquantChannelM128H512) out.rotation_signs = region.parent->data + g.bytes - g.shape.back()*2;
    out.ndim             = 2;
    out.n = out.shape[0] = out.padded_shape[0] = dimension(view.shape[0]);
    out.k = out.shape[1] = out.padded_shape[1] = dimension(view.shape[1]);
    if (quant_library::is_type(g.format)) {
        const auto row=region.begin/g.shape.back();
        if(region.begin%g.shape.back() || row%128 || out.n%128 || out.k!=g.shape.back())throw std::invalid_argument("generic projection slice must preserve K and M128 panels");
        out.qdata=region.parent->data+sizeof(quant_library::Header)+row*g.code_bytes_per_row;
        out.scales=region.parent->data+g.scale_offset+(row/128)*g.scale_row_bytes;
        out.qhigh=region.parent->data+g.scale_offset+g.scale_bytes+(row/128)*4;
        if(g.layout==QuantLayout::ShifterLibraryH512)out.rotation_signs=region.parent->data+g.bytes-out.k*2;
        out.group_size=out.group=g.group_size;out.scale_dtype=DType::BF16;
        out.scale_nb[1]=g.scale_row_bytes;
        return out;
    }
    if (g.layout == QuantLayout::Contiguous) {
        out.qdata = region.parent->data + mul(region.begin, word_bytes(g.format));
        return out;
    }
    if (g.shape.size() < 2 || view.shape[1] != g.shape.back()) {
        throw std::invalid_argument("quantized native Weight requires unchanged parent K");
    }
    if (packed_balanced_layout(g.layout)) {
        const auto k = g.shape.back();
        const auto row = region.begin / k;
        if (region.begin % k || row % 128 || out.n % 128)
            throw std::invalid_argument("packed balanced slice must preserve M128 panels");
        const auto scales = region.parent->data + g.scale_offset;
        const auto signs = scales + g.scale_bytes;
        out.qdata = region.parent->data;
        out.scales = scales + row / 128 * g.scale_row_bytes;
        out.rotation_signs = signs;
        out.pre_rotation_scales = signs + (1 + row / 128) * k * 2;
        out.qhigh = region.parent->data + g.bytes - g.shape.front() / 128 * 4 + row / 128 * 4;
        out.group_size = out.group = out.k;
        out.scale_dtype = DType::BF16;
        out.scale_ne[0] = 128;
        out.scale_ne[1] = out.k;
        out.scale_ne[2] = out.n / 128;
        out.scale_nb[0] = 2;
        out.scale_nb[1] = g.scale_row_bytes;
        return out;
    }
    const auto planes = weight_row_planes(region);
    if (planes.row_begin % g.scale_block_rows || planes.row_count % g.scale_block_rows) {
        throw std::invalid_argument("native weight view splits a scale tile");
    }
    out.padded_shape[1]     = dimension(g.padded_columns);
    if (g.layout == QuantLayout::PquantChannelM128BalancedH512) {
        const auto end = g.scale_offset + g.scale_bytes;
        out.rotation_signs = region.parent->data + end;
        out.pre_rotation_scales = region.parent->data + end + (1 + planes.row_begin/128)*g.shape.back()*2;
    }
    if (g.layout == QuantLayout::PquantChannelM128A4AffineH512) {
        const auto end = g.scale_offset + g.scale_bytes;
        out.rotation_signs = region.parent->data + end;
        out.a4_correction_scales = region.parent->data + end + g.shape.back()*2 + planes.row_begin*2;
        out.a4_offsets = region.parent->data + end + g.shape.back()*2 + g.shape[g.shape.size()-2]*2 + planes.row_begin*2;
    }
    if(int domains=shi4_scale_domains(g.layout)) {
        const auto domain_rows=g.shape.front()/domains,domain=planes.row_begin/domain_rows;
        out.scale_ne[3]=dimension(domain_rows);
        if(planes.row_begin/domain_rows!=(planes.row_begin+planes.row_count-1)/domain_rows && (planes.row_begin!=0 || planes.row_count!=g.shape.front()))throw std::invalid_argument("partial SHI4 view crosses a scale domain");
        const auto signs=region.parent->data+g.scale_offset+g.scale_bytes;
        out.rotation_signs=signs;out.pre_rotation_scales=signs+(2+2*domain)*g.shape.back()*2;
    }
    out.qdata               = planes.codes;
    out.qhigh               = planes.high;
    out.scales              = planes.scales;
    out.group_size          = static_cast<std::uint32_t>(g.group_size);
    out.group               = g.group_size ? dimension(g.group_size) : 0;
    if (shi4_scale_domains(g.layout) || g.layout == QuantLayout::PquantChannelM128 || g.layout == QuantLayout::PquantChannelM128H512 || g.layout == QuantLayout::PquantChannelM128A4AffineH512 || g.layout == QuantLayout::PquantChannelM128BalancedH512) {
        out.scale_dtype = DType::BF16;
        out.scale_ne[0] = 128;
        out.scale_ne[1] = out.k;
        out.scale_ne[2] = out.n/128;
        out.scale_nb[0] = 2;
        out.scale_nb[1] = static_cast<std::int64_t>(g.scale_row_bytes);
    }
    return out;
}

} // namespace shifter_native
