// The hyper-connection read of a narrow window: Radiance's one-launch read with our SQ8 matrices (hc-sq8-w1.hip).
#include "shifter/kernels/hip/pass/pass.h"
#include "hc-sq8-w1.hip"

namespace shifter_native::ops::pass {

std::size_t mixer_scratch_bytes(int rows) { return std::size_t(rows) * (kPartBytes + kHcMax * sizeof(float)); }

std::size_t mixer_counters() { return kMaxMixCtr + kSyncCtr; }

hipError_t mixer(const PackedHcRead& a, void* scratch, unsigned* counters, int rows, hipStream_t stream, bool exact) {
    using E = PackedRowEncoding;
    if (rows < 1 || rows > kWideRows || (a.encoding != E::SQ8 && !(exact && float_encoding(a.encoding)))) return hipErrorInvalidValue;
    const auto codes = [](const PackedRows& w) { return reinterpret_cast<const int8_t*>(w.codes); };
    const auto scales = [](const PackedRows& w) { return reinterpret_cast<const unsigned short*>(w.scales); };
    const auto signs = [](const PackedRows& w) { return reinterpret_cast<const int8_t*>(w.signs); };
    HcArgs p{};
    p.h = static_cast<const unsigned short*>(a.residual);
    p.w = a.norm;
    p.dcodes = codes(a.down); p.dscale = scales(a.down); p.dsigns = signs(a.down);
    if (a.injection) { p.icodes = codes(a.inject); p.iscale = scales(a.inject); p.isigns = signs(a.inject); }
    p.ucodes = codes(a.up); p.uscale = scales(a.up);
    p.dbuf = static_cast<unsigned short*>(scratch);
    p.scale = reinterpret_cast<float*>(static_cast<unsigned char*>(scratch) + rows * kPartBytes);
    p.inj = static_cast<unsigned short*>(a.injection);
    p.x = static_cast<unsigned short*>(a.output);
    p.ctr = counters;
    p.sync = counters + kMaxMixCtr;
    p.rows = 1;
    p.hrow = kHN; p.irow = kHC; p.xrow = kN;
    p.eps = a.epsilon;
    p.wadd = 1.0f;      // our gain is stored as an offset from one
    p.nb_all = kGxb;
    if (a.encoding != E::SQ8)
        return (a.encoding == E::SQ9 ? emit_multi<true, E::SQ9>(stream, p, unsigned(rows)) : emit_multi<true, E::BF16>(stream, p, unsigned(rows))) == RAD_OK
            ? hipSuccess : hipErrorLaunchFailure;
    return (rows == 1 && !exact ? emit_piece<true>(stream, p, 1) : emit_multi<true>(stream, p, unsigned(rows))) == RAD_OK ? hipSuccess : hipErrorLaunchFailure;
}
} // namespace shifter_native::ops::pass
