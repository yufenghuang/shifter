#pragma once
// Shared helpers of the "moefuse" group: the fused routed-expert decode kernels of moefuse.
// Layout constants (routing record, scratch, aux) and the arithmetic helpers of the original, written so that the result is
// bit-identical to the original pipelines.
#include "../kernel.h"

namespace moefuse {

using u32 = std::uint32_t;
using i32 = std::int32_t;

constexpr u32 D = 2048, FF = 512, EXPERTS = 256;

// ---- routing record (words at args.routeBase) and scratch layout (words) ----
constexpr u32 REC_SEL = 0, REC_COEF = 64, REC_COUNT = 136, REC_NDIST = 137, REC_DIST = 140, REC_MASK = 204, REC_ROUTES = 268;
constexpr u32 REC_SLOTCNT = 340;
constexpr u32 SCR_LOGITS = 512, SCR_XR = 4096, SCR_ACT = 69632, SCR_ACTR = 106496;
constexpr u32 SCR_CPU_REPLY = SCR_ACTR + 9 * 512;
constexpr u32 CARRY_SINK = 511, CARRY_MAGIC = 0x6d2b79f5u;
constexpr u32 DOWN_EXPERT_BYTES = 2048 * 288, DOWN_EXPERT_CHUNKS = DOWN_EXPERT_BYTES / 2048;

// Passes of 9 to 32 tokens have a scratch buffer of their own (words). Route ranks take four bits a token: one word per eight tokens.
namespace wide {
constexpr u32 TOKENS = 32, JOBS = TOKENS * 8, PAIRS = TOKENS * 9;
constexpr u32 REC_SEL = 0, REC_COEF = REC_SEL + JOBS, REC_NDIST = REC_COEF + PAIRS, REC_DIST = REC_NDIST + 32;
constexpr u32 REC_MASK = REC_DIST + JOBS, REC_ROUTES = REC_MASK + JOBS;                    // routes: [4][JOBS]
constexpr u32 LOGITS = REC_ROUTES + 4 * JOBS, ROUTER_ROWS = 257;
constexpr u32 XR_KIND = TOKENS * D;                                                       // inputs of the shared gate and up (floats)
constexpr u32 XR = (LOGITS + TOKENS * ROUTER_ROWS + 63) / 64 * 64, XH = XR + 3 * XR_KIND;    // XH: routed input, f16 pairs
constexpr u32 ACT = XH + TOKENS * D / 2, ACTR = ACT + PAIRS * FF;                          // ACTR: bf16 pairs
constexpr u32 PART = ACTR + PAIRS * FF / 2;                                               // scaled down-projection outputs (moefuse_down_lanes.cpp)
// The work list of the kernels that take at most eight tokens an expert: a job is an expert and up to eight of its tokens (an expert
// chosen by more has several, one behind the other). Words of a job: the expert, the number of tokens, then their pairs (token * 9 + route), two a word.
constexpr u32 REC_NWORK = REC_NDIST + 1, WORK_WORDS = 8, WORK = PART + PAIRS * D;
constexpr u32 WORDS = WORK + JOBS * WORK_WORDS;
static_assert(WORDS == 1052800);                                                         // the host's allocation (weights.cpp)
constexpr u32 CODES = ACTR, CODE_SCALES = CODES + PAIRS * FF / 4;                          // moefuse_down_int8_wide.cpp: INT8 rows in ACTR's place, a scale a row
inline u32 route(const u32* scratch, u32 slot, u32 token) {
    return (scratch[REC_ROUTES + (token >> 3) * JOBS + slot] >> (4 * (token & 7u))) & 15u;
}
}  // namespace wide

// ---- aux layout (bytes); the books after AUX_BOOK_G depend on the gate format (b14: 1024 words, b17: 384 words) ----
constexpr u32 BANK_EXPERTS = 256;
constexpr u32 AUX_SC_GATE = 0, AUX_SC_UP = BANK_EXPERTS * 1024, AUX_SC_DOWN = 2 * BANK_EXPERTS * 1024;
constexpr u32 AUX_SC_SG = AUX_SC_DOWN + BANK_EXPERTS * 4096, AUX_SC_SU = AUX_SC_SG + 1024, AUX_SC_SD = AUX_SC_SU + 1024;
constexpr u32 AUX_SIGN_R = AUX_SC_SD + 4096, AUX_SIGN_RU = AUX_SIGN_R + 2048, AUX_SIGN_SG = AUX_SIGN_RU + 2048;
constexpr u32 AUX_SIGN_SU = AUX_SIGN_SG + 2048, AUX_SIGN_RD = AUX_SIGN_SU + 2048, AUX_SIGN_SD = AUX_SIGN_RD + 512;
constexpr u32 AUX_BOOK_G = AUX_SIGN_SD + 512;
template<int GB> constexpr u32 aux_book_u1() { return AUX_BOOK_G + 4 * (GB == 17 ? 384 : GB == 14 ? 1024 : GB == 12 ? 256 : 0); }
constexpr u32 AUX_BOOK_D = AUX_BOOK_G + 8192;              // the down bank's book(s): past any pair of gate and up books

// shared expert weights inside sharedW (BENCH_COPIES = 1: sharedCopy() == 0)
constexpr u32 SH_GATE = 0, SH_UP = 1048576, SH_DOWN = 2097152, SH_BYTES = 3145728;

constexpr float H512 = 0.04419417382415922f;

// The common constants of every moefuse dispatch (sharedBits: the shared expert's format, 0 = SQ8; read by the lane kernels of the
// formats other than SQ3_K_XL's, which take it at run time).
struct Args { u32 tokens, flags, routeBase, sharedBits, reserved, xpfChunks; };

inline float asf(u32 bits) { return sycl::bit_cast<float>(bits); }
inline u32 asu(float value) { return sycl::bit_cast<u32>(value); }

inline float round_bf16(float value) {
    const u32 bits = asu(value);
    return asf((bits + 0x7fffu + ((bits >> 16u) & 1u)) & 0xffff0000u);
}
inline float bf16w(u32 bits) { return asf(bits << 16); }

// ByteAddressBuffer.Load of a 4-aligned byte address
inline u32 ld(const u32* buffer, u32 byte_address) { return buffer[byte_address >> 2]; }

inline float scale_at(const u32* aux, u32 base, u32 row) {
    const u32 w = ld(aux, (base + row * 2) & ~3u);
    return bf16w((w >> (((base + row * 2) & 2u) * 8u)) & 65535u);
}

struct f4 { float x, y, z, w; };

// signs: 4 bytes (0xFF = negative)
// Four sign bytes of a projection that is not rotated (a BF16 shared expert): the rotation kernels round its input to BF16 and write it as it is.
constexpr u32 PLAIN_SIGN = 0x02020202u;
inline f4 apply_signs(f4 x, u32 packed) {
    return {((packed & 255u) == 255u) ? -x.x : x.x, (((packed >> 8) & 255u) == 255u) ? -x.y : x.y,
            (((packed >> 16) & 255u) == 255u) ? -x.z : x.z, ((packed >> 24) == 255u) ? -x.w : x.w};
}
inline f4 fma4(f4 a, f4 b, f4 c) {
    return {sycl::fma(a.x, b.x, c.x), sycl::fma(a.y, b.y, c.y), sycl::fma(a.z, b.z, c.z), sycl::fma(a.w, b.w, c.w)};
}
inline f4 load4(const float* p) { return {p[0], p[1], p[2], p[3]}; }

// The original pipelines run with fp32 denormals flushed to zero (measured: g / (1 + exp(-g)) is 0 where the reciprocal of the
// denominator is denormal, g <= -87.4); the SYCL module keeps denormals, so the kernels flush where a denormal can appear.
inline float ftz(float x) {
    const u32 bits = asu(x);
    return (bits & 0x7f800000u) == 0 ? asf(bits & 0x80000000u) : x;
}
// Transcendentals as the original lowering does them (native math unit): exp = exp2(x * log2 e), a / b = a * rcp(b).
inline float vexp(float x) { return sycl::native::exp(x); }
inline float vdiv(float a, float b) { return ftz(a * ftz(sycl::native::recip(b))); }

// roundBF16(roundBF16(g / (1 + exp(-g))) * u) of the two bf16-rounded projections
inline float swiglu_of(float vg, float vu, float sg, float su) {
    const float g = round_bf16(ftz(vg * sg)), u = round_bf16(ftz(vu * su));
    return round_bf16(ftz(round_bf16(vdiv(g, 1.0f + vexp(-g))) * u));
}

// WaveActiveSum of a 32-lane wave: the order of the original lowering.
template<class T> inline T wave_sum(const sycl::sub_group& sg, T x) {
#if MOEFUSE_WAVE_SUM_BUILTIN
    return sycl::reduce_over_group(sg, x, sycl::plus<T>());
#else
#pragma unroll
    for (u32 m = 1; m < 32; m <<= 1) x = x + sycl::permute_group_by_xor(sg, x, m);
    return x;
#endif
}
template<class T> inline T wave_max(const sycl::sub_group& sg, T x) { return sycl::reduce_over_group(sg, x, sycl::maximum<T>()); }

// Hadamard-512 rotation of one 512 block held by a wave: element 128n + 4*lane + j <-> register 4n + j.
inline void fwht512(float (&v)[16], u32 lane, const sycl::sub_group& sg) {
#pragma unroll
    for (u32 n = 0; n < 4; ++n) {
        const float a0 = v[4 * n], a1 = v[4 * n + 1], a2 = v[4 * n + 2], a3 = v[4 * n + 3];
        const float b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
        v[4 * n] = b0 + b2; v[4 * n + 2] = b0 - b2; v[4 * n + 1] = b1 + b3; v[4 * n + 3] = b1 - b3;
    }
#pragma unroll
    for (u32 s = 0; s < 5; ++s) {
        const u32 m = 1u << s;
        const float sgn = (lane & m) != 0 ? -1.0f : 1.0f;
#pragma unroll
        for (u32 k = 0; k < 16; ++k) {
            const float o = sycl::permute_group_by_xor(sg, v[k], m);
            v[k] = sycl::fma(v[k], sgn, o);
        }
    }
#pragma unroll
    for (u32 j = 0; j < 4; ++j) {
        const float a = v[j], b = v[4 + j], c = v[8 + j], d = v[12 + j];
        v[j] = a + b; v[4 + j] = a - b; v[8 + j] = c + d; v[12 + j] = c - d;
    }
#pragma unroll
    for (u32 j = 0; j < 4; ++j) {
        const float a = v[j], b = v[4 + j], c = v[8 + j], d = v[12 + j];
        v[j] = a + c; v[8 + j] = a - c; v[4 + j] = b + d; v[12 + j] = b - d;
    }
}

// f16 helpers (bit patterns)
inline float f16_to_f32(u32 bits) { return float(sycl::bit_cast<sycl::half>(std::uint16_t(bits & 0xffffu))); }
inline u32 f32_to_f16(float v) { return u32(sycl::bit_cast<std::uint16_t>(sycl::half(v))); }
inline u32 f16pair_of_mags(u32 b0, u32 b1) { return f32_to_f16(float(b0)) | (f32_to_f16(float(b1)) << 16); }
inline u32 f16pair_of_bytes(u32 b0, u32 b1) {
    return f32_to_f16(float(i32(b0 << 24) >> 24)) | (f32_to_f16(float(i32(b1 << 24) >> 24)) << 16);
}

}  // namespace moefuse
