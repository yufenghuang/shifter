#pragma once

#include "shifter/kernels/hip/linear/pquant/dispatch.h"
#include "shifter/kernels/hip/linear/pquant/a16_matrix.h"
#include "shifter/kernels/hip/linear/pquant/materialize.h"
#include "shifter/kernels/hip/linear/pquant/float_rows.h"
#include "shifter/kernels/hip/linear/pquant/packed_hyperconnection.h"
#include "shifter/recipes/types/hip/native/core/device.h"

namespace shifter_native::models::qwen4_moe {

struct ProjectionOperand {
    int rows, width;
    bool packed, host_resident, joined;
    const void* signs;
    ops::PackedRowEncoding encoding;
    int tile_columns;
    bool grouped;

    bool device_sq8() const {
        return packed && !host_resident && encoding == ops::PackedRowEncoding::SQ8;
    }
    // Rows computed in floating point: SQ9 and plain BF16 (an unpacked bank).
    bool float_rows() const {
        return !host_resident && encoding == (packed ? ops::PackedRowEncoding::SQ9 : ops::PackedRowEncoding::BF16);
    }
    // Rows without group states, read in place by the channel kernels.
    bool device_channel() const { return device_sq8() || float_rows(); }
};

inline constexpr int kWideBankRows = 65536;

enum class LinearRoute { Blas, Vector, Token, G4, Sq8Narrow, FloatRows,
                         PackedColumns, A8Materialized, Bf16Materialized };

struct ProjectionWorkload {
    int columns, rows, first;
    bool contiguous, batched, a8_decode, a8_prefill, prefer_decode;
    int g4_limit;
    bool exact = false;     // one column takes the arithmetic of a window
};

inline bool supports_sliced_projection(const ProjectionOperand& bank, int columns, int first,
                                       int rows, int limit, bool exact, const DeviceCapabilities& device) {
    using E = ops::PackedRowEncoding;
    return bank.packed && !bank.host_resident && !bank.joined &&
        (bank.encoding == E::SQ4 || bank.encoding == E::SQ5 || bank.encoding == E::SQ6) &&
        !bank.tile_columns && bank.grouped && bank.rows >= 256 &&
        bank.rows < kWideBankRows && !first && rows == bank.rows &&
        columns >= (exact ? 1 : 2) && columns <= limit && ops::supports_g4_sliced(device, bank.width, bank.rows);
}

inline LinearRoute resolve_projection(const ProjectionOperand& b, const ProjectionWorkload& w,
                                      const DeviceCapabilities& device) {
    // Wide BF16 batches go straight to the library; SQ9 rows are decoded for it. SQ9 scales come in panels of 128 rows.
    if (b.float_rows() && w.contiguous && !w.first && w.rows == b.rows && ops::detail::float_window_supported(b.rows, b.width) &&
        (b.packed ? b.rows % 128 == 0 : w.columns <= ops::detail::kFloatWindow))
        return LinearRoute::FloatRows;
    if (!b.packed) return LinearRoute::Blas;
    if (!w.a8_decode && w.contiguous &&
        supports_sliced_projection(b, w.columns, w.first, w.rows, w.g4_limit, w.exact, device))
        return LinearRoute::G4;
    if (w.columns == 1)
        return !b.signs && (!w.a8_decode || w.rows < 2048) ? LinearRoute::Vector : LinearRoute::Token;
    if (w.columns <= 16 && !w.prefer_decode && b.device_sq8() && w.contiguous &&
        ops::supports_sq8_narrow(device, b.width, w.rows, b.signs != nullptr))
        return LinearRoute::Sq8Narrow;
    if (!w.a8_decode && b.width % 8 == 0 && w.columns <= (b.rows >= kWideBankRows ? 4 : 8))
        return LinearRoute::PackedColumns;
    if (w.a8_prefill && b.encoding != ops::PackedRowEncoding::SQ9 && w.columns >= 64 && b.rows < kWideBankRows && b.width % 512 == 0 &&
        b.rows % 128 == 0 && !w.first && w.rows == b.rows)
        return LinearRoute::A8Materialized;
    return LinearRoute::Bf16Materialized;
}

enum class HeadRole { Output, Proposal, Other };
enum class HeadRoute { Linear, Sq6, Sq6Rounded, Sq8, Sq8Rounded, ProposalSq4 };

inline HeadRoute resolve_head(HeadRole role, const ProjectionOperand& bank, int columns,
                              bool batched, bool a8_decode, const DeviceCapabilities& device) {
    using E = ops::PackedRowEncoding;
    if (a8_decode || !bank.packed || bank.host_resident || (bank.tile_columns && bank.tile_columns != ops::kHeadPlanes)) return HeadRoute::Linear;
    if (role == HeadRole::Output) {
        if (bank.encoding == E::SQ6 && ops::supports_g4_head(device, bank.width, bank.rows, columns))
            return batched && columns > 4 ? HeadRoute::Sq6Rounded : HeadRoute::Sq6;
        if (bank.encoding == E::SQ8 && !bank.joined &&
            ops::supports_sq8_head(device, bank.width, bank.rows, columns))
            return batched && columns > 4 ? HeadRoute::Sq8Rounded : HeadRoute::Sq8;
    }
    if (role == HeadRole::Proposal && bank.grouped && ops::supports_g4_head(device, bank.width, bank.rows, columns)) {
        // Rows gathered from the SQ6 output head: the output head's own schedules and rounding.
        if (bank.encoding == E::SQ6) return batched && columns > 4 ? HeadRoute::Sq6Rounded : HeadRoute::Sq6;
        // The artifact's SQ4 proposal head. One column also takes the WMMA window (a single sequence).
        if (bank.encoding == E::SQ4 && (columns >= 2 || !batched)) return HeadRoute::ProposalSq4;
    }
    return HeadRoute::Linear;
}

// This schedule avoids a slow cuBLAS kernel for the Qwen4 router at moderate widths.
inline bool prefer_router_mma(int columns, int width, bool contiguous_bf16) {
    return columns >= 2 && columns <= 512 && width == 2048 && contiguous_bf16;
}

inline bool supports_shared_gdn_controls(const ProjectionOperand& a, const ProjectionOperand& b,
                                         const ProjectionOperand& qkv) {
    return a.device_channel() && b.device_channel() && a.rows == 32 && b.rows == a.rows &&
        a.width == qkv.width && b.width == a.width && a.signs == qkv.signs && b.signs == qkv.signs;
}

inline bool supports_joined_qkv(const ProjectionOperand& q, const ProjectionOperand& k,
                                const ProjectionOperand& v, const ProjectionOperand& out) {
    return q.device_channel() && k.encoding == q.encoding && v.encoding == q.encoding && k.device_channel() &&
        v.device_channel() && out.device_channel() &&
        q.width == 2048 && q.rows == 8192 && k.width == q.width && k.rows == 512 &&
        v.width == q.width && v.rows == k.rows && out.width == q.rows / 2 &&
        out.rows == q.width && q.signs == k.signs && q.signs == v.signs;
}

inline bool supports_joined_gdn(const ProjectionOperand& qkv, const ProjectionOperand& z,
                                const ProjectionOperand& out) {
    return out.device_channel() && qkv.width == 2048 && qkv.rows == 8192 && z.width == qkv.width &&
        z.rows == 4096 && out.width == z.rows && out.rows == qkv.width && qkv.signs == z.signs;
}

inline constexpr int kNarrowHcColumns = 256;

inline bool prefer_narrow_hyperconnection(int width, bool use_decode) {
    return use_decode || (width > 4 && width <= kNarrowHcColumns);
}

// The three banks of a mixer as the packed kernels take them: one encoding, one rotation, rank 256, rows not tiled.
// A mixer without injection gates passes its down bank twice.
inline bool supports_packed_hyperconnection(const ProjectionOperand& up, const ProjectionOperand& down, const ProjectionOperand& inject,
                                            int streams, int width, const DeviceCapabilities& device) {
    return up.device_channel() && down.device_channel() && down.encoding == up.encoding && inject.encoding == up.encoding &&
        ops::supports_sq8_hc_up_mix(device, streams, width, up.width, up.rows, up.signs != nullptr) &&
        down.width == streams * width && inject.width == down.width && down.rows == 256 && (inject.rows == streams || inject.rows == down.rows) &&
        (down.signs || !down.packed) && down.signs == inject.signs &&
        !up.tile_columns && !down.tile_columns && !inject.tile_columns;
}
// The kernels of wide prefill windows: INT8 products for SQ8 rows, BF16 products for SQ9 and BF16 rows.
inline bool supports_wide_hyperconnection(const ProjectionOperand& up, const ProjectionOperand& down, const ProjectionOperand& inject,
                                          int streams, int width, const DeviceCapabilities& device) {
    return (up.float_rows() || !ops::detail::pquant_int8_outlier_protection()) &&
        supports_packed_hyperconnection(up, down, inject, streams, width, device);
}

inline bool prefer_narrow_gdn(int width, bool a8_decode, bool supports_decode) {
    return width > 1 && width <= 31 && !a8_decode && supports_decode;
}

inline bool supports_fused_narrow_moe(const ProjectionOperand& gate, const ProjectionOperand& down,
                                     const ProjectionOperand& shared_gate, const ProjectionOperand& shared_up,
                                     const ProjectionOperand& shared_down, int width, int intermediate,
                                     int shared, int experts) {
    using E = ops::PackedRowEncoding;
    const auto encoding = shared_gate.encoding;
    const bool float_shared = shared_gate.float_rows() && shared_up.float_rows() && shared_down.float_rows();
    return shared == intermediate &&
        gate.packed && !gate.host_resident && down.packed && !down.host_resident &&
        gate.width == width && gate.rows == experts * 2 * intermediate &&
        down.width == intermediate && down.rows == experts * width &&
        (float_shared || (shared_gate.packed && shared_up.packed && shared_down.packed)) &&
        !shared_gate.host_resident && !shared_up.host_resident && !shared_down.host_resident &&
        shared_up.encoding == encoding && shared_down.encoding == encoding &&
        (encoding == E::SQ4 || encoding == E::SQ5 || encoding == E::SQ6 || encoding == E::SQ8 || float_shared) &&
        shared_gate.width == width && shared_gate.rows == shared &&
        shared_up.width == width && shared_up.rows == shared &&
        shared_down.width == shared && shared_down.rows == width &&
        shared_gate.signs == shared_up.signs && (shared_down.signs || encoding == E::BF16);
}

} // namespace shifter_native::models::qwen4_moe
