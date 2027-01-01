// SQ8 hyperconnection read for Qwen4-35B decode (n 2048, hc 4, lowrank 256).
//
// This is Radiance's one-grid hc_read (libr4d/r4d_hc_bf16.hip, hc_read_fused_kernel) with its two
// E4M3 matrix readers replaced by readers of the checkpoint's SQ8 planes; everything around them
// is the native arithmetic, in the native order, with the native narrowing points:
//
//     N   = bf16( h * rsqrt(mean(h^2) + eps) * (w + wadd) )        grouped norm, one scale a stream
//     d   = bf16( silu( W_down @ N / hc ) )                          kernel A, one column a wave pair
//     inj = bf16( W_inj @ N )                                        kernel A's extra block (Shifter: the write applies 2 sigmoid(inj / 4))
//     u   = bf16( sigmoid( W_up @ d ) )                              kernel B
//     x   = bf16( mean_c( u[c] * N[c] ) )                            kernel B
//     q, qs (and rq, rqs): the native int8 codes of x                the same finisher
//
// W_down and W_inj are SQ8 with the signed-H512 transform along K = hc * n = 8192: the rotation
// is applied to N once in the workgroup (Shifter's signed_h512_warp, the A16 convention of the
// other Step 3 pilots: the rotated values are narrowed to bf16), then each row is an int8 dot with
// fp32 FMAs and one BF16 row scale. W_up is SQ8 with the identity transform: int8 rows against the
// bf16 `d`, one BF16 row scale after the four-thread reduction.
//
// A blocks load their weight words (8 x 16 B a lane) at the start, beside the stream loads, so the
// weight latency hides under the norm and the rotation. Every wave takes half a row.
#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <mutex>
#include "r4d.h"
#include "r4d_emit.h"
#include "r4d_common.h"
#include "r4d_chain.h"
#include "r4d_gdn_args.h"
#include "r4d_gdn_wmma.h"
#include "r4d_fwht.h"
#include "r4d_q8.h"
#include "r4d_args.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"
#include "shifter/kernels/hip/common/wait_limit.cuh"
#include "shifter_quant/hip/hadamard.cuh"

#ifdef HC_TRACE_ON
// Phase timestamps for the local timing harness: block x writes its markers to g_trace[x * 16 + k].
__device__ unsigned long long* g_trace = nullptr;
#define HC_MARK(k) do { if (threadIdx.x == 0 && g_trace) g_trace[(size_t)blockIdx.x * 16 + (k)] = (unsigned long long)wall_clock64(); } while (0)
#define HC_MARKT(t, k) do { if (threadIdx.x == 0 && g_trace) g_trace[(size_t)(t) * 16 + (k)] = (unsigned long long)wall_clock64(); } while (0)
#elif defined(R4D_CHAIN_LOG)
#define HC_MARK(k) do { } while (0)
// Four points a role: A blocks: norm, rotation, dots, published; B blocks: every A block seen, d, gains, end.
#define HC_MARKT(t, k) do { constexpr int w_ = (k) == 1 || (k) == 9 ? 0 : (k) == 3 || (k) == 10 ? 1 : (k) == 4 || (k) == 11 ? 2 : (k) == 5 || (k) == 12 ? 3 : -1; if constexpr (w_ >= 0) r4d_chain_log_point(w_); } while (0)
#else
#define HC_MARK(k) do { } while (0)
#define HC_MARKT(t, k) do { } while (0)
#endif
namespace {

constexpr int kWave = 32, kThreads = 256, kWaves = kThreads / kWave;
constexpr int kHcMax = 8;
constexpr int kUpRows = 64;          // rows of W_up a workgroup owns, before kRpt
constexpr int kUpTB = 128;           // channels a workgroup finishes: one activation scale group
constexpr int kRpt = 2;              // rows of W_up a thread
constexpr int kKG = 16;              // K groups of 512 values of N (4 channels of 2048)
constexpr int kQ = 4;                // row quarters of W_down (64 rows) an A block can own
constexpr int kRowsQ = 64;           // rows of W_down an A block owns
constexpr int kRpw = kRowsQ / 8;     // rows of W_down a wave owns
constexpr int kHC = 4, kN = 2048, kLR = 256, kHN = kHC * kN;
constexpr int kBR = kUpRows * kRpt;  // rows of W_up a B block owns
constexpr int kIpb = kBR / kHC;      // channels a B block owns
constexpr unsigned kGxa = kKG * kQ;        // A blocks a row: a K group by a row quarter
constexpr unsigned kGxb = kN / kIpb;       // B blocks
constexpr unsigned kMaxMixCtr = 2048;
constexpr unsigned kSyncCtr = 3;
// Scratch a row: the sixteen K-group partial sums of W_down's 256 rows and of the inject rows (fp32),
// then (past every row's) the four stream scales.
constexpr long long kPartBytes = (long long)kKG * kLR * 4 + (long long)kKG * kHC * 4;

__device__ __forceinline__ float sigmoidf_(float v) { return 1.0f / (1.0f + __expf(-v)); }
__device__ __forceinline__ float siluf_(float v) { return v * sigmoidf_(v); }
__device__ __forceinline__ float nbf(float v) { return bf2f(f2bf(v)); }

typedef __attribute__((address_space(1))) const unsigned short* hc_gu16;
__device__ __forceinline__ uint32_t bfw(const unsigned short* p) { return *(hc_gu16)p; }
__device__ __forceinline__ float bfw_f(uint32_t w) { return __uint_as_float(w << 16); }

__device__ __forceinline__ void bf16x8(const uint4& v, float* f) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[2 * i] = __uint_as_float(w[i] << 16);
        f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
}

// Sixteen int8 codes of a uint4 to floats, in order.
__device__ __forceinline__ void i8x16_f(const uint4& c, float* f) {
    const uint32_t w[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[4 * i + 0] = (float)((int32_t)(w[i] << 24) >> 24);
        f[4 * i + 1] = (float)((int32_t)(w[i] << 16) >> 24);
        f[4 * i + 2] = (float)((int32_t)(w[i] << 8) >> 24);
        f[4 * i + 3] = (float)((int32_t)w[i] >> 24);
    }
}

// The native finisher's rotated codes (hc_rot_group): the group's four-values-a-lane vector through
// the unnormalised 128-wide Hadamard, its own absmax and int8 codes.
template <bool I8>
__device__ __forceinline__ void hc_rot_group(float* v, int lane, unsigned char* qg, float* sg) {
    r4d_fwht_wave<kUpTB>(v, lane);
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[j]));
    m = r4d_wave_max(m);
    constexpr float kTop = I8 ? 127.0f : 448.0f;
    const float sc = m > 0.0f ? m * (1.0f / kTop) : 1.0f;
    if (lane == 0) *sg = sc;
    const float inv = 1.0f / sc;
    static_assert(I8, "the int8 trunk is the only form this read serves");
    unsigned b = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        b |= ((unsigned)(int)rintf(fminf(fmaxf(v[j] * inv, -127.0f), 127.0f)) & 0xFFu) << (8 * j);
    *(unsigned*)(qg + lane * 4) = b;
}

// B blocks hold here until every A block has published `d` and the scales (the native wait).
__device__ __forceinline__ void hc_role_wait(unsigned int* __restrict__ sync, unsigned na,
                                             unsigned nb_all) {
    if (threadIdx.x == 0) {
        shifter_native::ops::common::WaitLimit limit;
        while (__hip_atomic_load(&sync[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < na) {
            __builtin_amdgcn_s_sleep(1);
            if (limit.over(50000000ull)) __builtin_trap();
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        if (__hip_atomic_fetch_add(&sync[2], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u ==
            nb_all) {
            __hip_atomic_store(&sync[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&sync[1], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&sync[2], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

struct HcArgs {
    const unsigned short* h;
    const float* w;
    const int8_t* dcodes;
    const unsigned short* dscale;
    const int8_t* dsigns;
    const int8_t* icodes;
    const unsigned short* iscale;
    const int8_t* isigns;
    const int8_t* ucodes;
    const unsigned short* uscale;
    unsigned short* dbuf;
    float* scale;
    unsigned short* inj;
    unsigned short* x;
    unsigned char* q;
    float* qs;
    unsigned char* rq;
    float* rqs;
    unsigned int* ctr;
    unsigned int* sync;
    long rows, hrow, irow, xrow, qrow, srow, rqrow, rsrow;
    float eps, wadd;
    unsigned na, nb_all;
};

// ---------------------------------------------------------------------------------------- kernel A
// An A block owns one 512-wide group g of N (16 groups over the four streams) and one quarter q of
// W_down's rows. It reads its stream's 2048 values for the norm, rotates only its own group (with the
// down signs, and with the inject signs for the inject row it also owns) and dots 64 rows' 512 codes
// with it. The partial sums over K go to `dpart[g][row]` and `ipart[g][row]`; the B blocks add the
// sixteen partials, apply the row scale and the SiLU. Rotating the whole vector in every block cost
// 2.1 µs a read in a local trace; one group costs a sixteenth of that.
__device__ __forceinline__ void sq8_a_body(const HcArgs& p, unsigned tk, unsigned by) {
    constexpr int PER = kN / kThreads;                       // values of the stream a thread
    __shared__ float s_part[kWaves];
    __shared__ __attribute__((aligned(16))) unsigned short s_n[512], s_rd[512], s_ri[512];
    __shared__ __attribute__((aligned(16))) int8_t s_sd[512], s_si[512];

    const long r = by;
    if (r >= p.rows) return;
    HC_MARK(0);
    const int tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const unsigned g = tk / kQ, q = tk % kQ;                 // K group, row quarter
    const unsigned c = g / (kN / 512), gi = g % (kN / 512);  // stream, group within it
    const bool has_inj = p.icodes != nullptr && p.inj != nullptr;
    const unsigned short* hp = p.h + r * p.hrow + (long)c * kN;
    float* const dpart = reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(p.dbuf) + r * kPartBytes);
    float* const ipart = dpart + kKG * kLR;

    // Every load this block makes before its first barrier, together.
    uint32_t hv[PER];
#pragma unroll
    for (int e = 0; e < PER; ++e) hv[e] = bfw(hp + tid + (long)e * kThreads);
    const float w0 = p.w[(long)g * 512 + tid], w1 = p.w[(long)g * 512 + 256 + tid];
    uint4 sg = make_uint4(0u, 0u, 0u, 0u);
    if (tid < 32) sg = ((const uint4*)(p.dsigns + (long)g * 512))[tid];
    else if (tid < 64 && has_inj) sg = ((const uint4*)(p.isigns + (long)g * 512))[tid - 32];
    const long row0 = (long)q * kRowsQ + wave * kRpw;
    uint4 wq[kRpw];
#pragma unroll
    for (int s2 = 0; s2 < kRpw; ++s2)
        wq[s2] = *(const uint4*)(p.dcodes + (row0 + s2) * kHN + (long)g * 512 + lane * 16);
    uint4 wi = make_uint4(0u, 0u, 0u, 0u);
    if (wave == 0 && has_inj) wi = *(const uint4*)(p.icodes + (long)q * kHN + (long)g * 512 + lane * 16);

    // Sum of squares of the stream, then the one rsqrt (the native expressions and order).
    float acc = 0.0f;
#pragma unroll
    for (int e = 0; e < PER; ++e) {
        const float v = bfw_f(hv[e]);
        acc += v * v;
    }
    acc = r4d_wave_sum(acc);
    if (lane == 0) s_part[wave] = acc;
    if (tid < 32) ((uint4*)s_sd)[tid] = sg;
    else if (tid < 64) ((uint4*)s_si)[tid - 32] = sg;
    __syncthreads();
    HC_MARK(1);
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < kWaves; ++k) ss += s_part[k];
    const float sc = __frsqrt_rn(ss / (float)kN + p.eps);
    if (tid == 0 && gi == 0 && q == 0 && p.scale) p.scale[r * kHcMax + c] = sc;

    // This group's 512 values of N (two a thread: stream positions gi*512 + tid and + 256).
    const uint32_t hs0 = gi == 0 ? hv[0] : gi == 1 ? hv[2] : gi == 2 ? hv[4] : hv[6];
    const uint32_t hs1 = gi == 0 ? hv[1] : gi == 1 ? hv[3] : gi == 2 ? hv[5] : hv[7];
    s_n[tid] = f2bf(bfw_f(hs0) * sc * (w0 + p.wadd));
    s_n[256 + tid] = f2bf(bfw_f(hs1) * sc * (w1 + p.wadd));
    __syncthreads();
    HC_MARK(3);

    // Signed H512 of the group: wave 0 with the down signs, wave 1 (concurrently) with the inject signs.
    if (wave == 0 || (wave == 1 && has_inj)) {
        float v[16];
        shifter_native::ops::detail::signed_h512_warp<512>(
            [&](int k) { return bf2f(s_n[k]); }, wave == 0 ? s_sd : s_si, v);
        unsigned short* dst = wave == 0 ? s_rd : s_ri;
#pragma unroll
        for (int i = 0; i < 16; ++i) dst[i * 32 + lane] = f2bf(v[i]);
    }
    __syncthreads();
    HC_MARK(4);

    // The wave's eight rows against the rotated group, a lane's sixteen codes at a time.
    float nf[16];
    bf16x8(*(const uint4*)(s_rd + lane * 16), nf);
    bf16x8(*(const uint4*)(s_rd + lane * 16 + 8), nf + 8);
    float tot[kRpw];
#pragma unroll
    for (int s2 = 0; s2 < kRpw; ++s2) {
        float wf[16];
        i8x16_f(wq[s2], wf);
        float a4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int t = 0; t < 16; ++t) a4[t & 3] = fmaf(wf[t], nf[t], a4[t & 3]);
        tot[s2] = r4d_wave_sum((a4[0] + a4[1]) + (a4[2] + a4[3]));
    }
    HC_MARK(5);
    float mine = tot[0];
#pragma unroll
    for (int s2 = 1; s2 < kRpw; ++s2)
        if (lane == s2) mine = tot[s2];
    if (lane < kRpw) dpart[(long)g * kLR + row0 + lane] = mine;
    if (wave == 0 && has_inj) {
        float ni[16], wf[16];
        bf16x8(*(const uint4*)(s_ri + lane * 16), ni);
        bf16x8(*(const uint4*)(s_ri + lane * 16 + 8), ni + 8);
        i8x16_f(wi, wf);
        float a4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int t = 0; t < 16; ++t) a4[t & 3] = fmaf(wf[t], ni[t], a4[t & 3]);
        const float t = r4d_wave_sum((a4[0] + a4[1]) + (a4[2] + a4[3]));
        if (lane == 0) ipart[g * kHC + q] = t;
    }
    HC_MARK(6);
}

// ---------------------------------------------------------------------------------------- kernel B
struct UpQuarter {
    uint4 c[4];
    float sc;
};

template <int RG, bool I8>
__device__ __forceinline__ void sq8_b_body(const HcArgs& p, unsigned bx, unsigned by) {
    extern __shared__ __attribute__((aligned(16))) unsigned short sdh[];   // [RG * kLR] bf16
    __shared__ unsigned short s_u[RG * kBR];
    const long r0 = (long)by * RG;
    if (r0 >= p.rows) return;
    HC_MARK(8);
    const int tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const long i0 = (long)bx * kIpb;

    // This thread's quarter of kRpt rows of W_up, requested first.
    const int t = tid >> 2, q4 = tid & 3;
    UpQuarter wq[kRpt];
#pragma unroll
    for (int m = 0; m < kRpt; ++m) {
        const int tt = t + kUpRows * m;
        const long j = (long)(tt / kIpb) * kN + i0 + tt % kIpb;
        const int8_t* wr = p.ucodes + j * kLR + q4 * (kLR / 4);
#pragma unroll
        for (int i = 0; i < 4; ++i) wq[m].c[i] = *(const uint4*)(wr + 16 * i);
        wq[m].sc = bf2f(p.uscale[j]);
    }

    float Npre[kHC];
    float hv[kHC], wv[kHC];
    const bool mine = RG * kIpb <= kThreads && tid < RG * kIpb;
    const int rl = mine ? tid / kIpb : 0, ii = tid - rl * kIpb;
    const long rr = r0 + rl < p.rows ? r0 + rl : p.rows - 1;
    if (mine) {
#pragma unroll
        for (int c = 0; c < kHC; ++c) {
            const long j = (long)c * kN + i0 + ii;
            hv[c] = bf2f(p.h[rr * p.hrow + j]);
            wv[c] = p.w[j];
        }
    }
    const float dscl = bf2f(p.dscale[tid]);   // tid < kLR: this thread's row of W_down
    hc_role_wait(p.sync, p.na, p.nb_all);
    HC_MARK(9);
    // d: the sixteen K-group partial sums of this row, the row scale, the SiLU.
    unsigned short dv[RG];
#pragma unroll
    for (int r = 0; r < RG; ++r) {
        unsigned short d = 0;
        if (r0 + r < p.rows) {
            const float* dp = reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(p.dbuf) +
                                                             (r0 + r) * kPartBytes);
            float a = 0.0f;
#pragma unroll
            for (int g = 0; g < kKG; ++g) a += dp[(long)g * kLR + tid];
            d = f2bf(siluf_(a * dscl * 0.25f));
        }
        dv[r] = d;
    }
    if (bx == 0 && tid < kHC && p.icodes != nullptr && p.inj != nullptr) {
        // The inject row's partial sums likewise (one block writes it).
#pragma unroll
        for (int r = 0; r < RG; ++r)
            if (r0 + r < p.rows) {
                const float* ip = reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(p.dbuf) +
                                                                 (r0 + r) * kPartBytes) + kKG * kLR;
                float a = 0.0f;
#pragma unroll
                for (int g = 0; g < kKG; ++g) a += ip[g * kHC + tid];
                p.inj[(r0 + r) * p.irow + tid] = f2bf(a * bf2f(p.iscale[tid]));
            }
    }
    if (mine) {
#pragma unroll
        for (int c = 0; c < kHC; ++c)
            Npre[c] = nbf(hv[c] * p.scale[rr * kHcMax + c] * (wv[c] + p.wadd));
    }
#pragma unroll
    for (int r = 0; r < RG; ++r) sdh[(long)r * kLR + tid] = dv[r];
    __syncthreads();
    HC_MARK(10);

    // W_up rows against d: int8 codes, fp32 FMAs, the quad's partial sums added, then the row scale.
    float acc[kRpt][RG];
#pragma unroll
    for (int m = 0; m < kRpt; ++m)
#pragma unroll
        for (int r = 0; r < RG; ++r) acc[m][r] = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float wf[kRpt][16];
#pragma unroll
        for (int m = 0; m < kRpt; ++m) i8x16_f(wq[m].c[i], wf[m]);
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const unsigned short* dr = sdh + (long)r * kLR + q4 * (kLR / 4) + 16 * i;
            float dvf[16];
            bf16x8(*(const uint4*)dr, dvf);
            bf16x8(*(const uint4*)(dr + 8), dvf + 8);
#pragma unroll
            for (int tq = 0; tq < 16; ++tq)
#pragma unroll
                for (int m = 0; m < kRpt; ++m) acc[m][r] = fmaf(wf[m][tq], dvf[tq], acc[m][r]);
        }
    }
#pragma unroll
    for (int m = 0; m < kRpt; ++m)
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            float a = acc[m][r];
            a += __shfl_xor(a, 1);
            a += __shfl_xor(a, 2);
            a *= wq[m].sc;
            if (q4 == 0) s_u[r * kBR + t + kUpRows * m] = f2bf(sigmoidf_(a));
        }
    __syncthreads();
    HC_MARK(11);

    // The stream mean over the channel's four sigmoid gains.
    if (mine) {
        const long r = r0 + rl;
        if (r < p.rows) {
            float a = 0.0f;
#pragma unroll
            for (int c = 0; c < kHC; ++c) a += bf2f(s_u[rl * kBR + c * kIpb + ii]) * Npre[c];
            a *= 0.25f;
            p.x[r * p.xrow + i0 + ii] = f2bf(a);
        }
    }
    HC_MARK(12);
    if ((!p.q && !p.rq) || !p.ctr) return;   // the current engine asks for the rotated codes alone

    // The last block covering a 128-channel group quantises it (kUpTB / kIpb of them cover one).
    constexpr int nb = kUpTB / kIpb;
    __threadfence();
    __syncthreads();
    __shared__ unsigned int s_arrived;
    const unsigned slot = by * (unsigned)(kN / kUpTB) + (unsigned)(i0 / kUpTB);
    if (tid == 0)
        s_arrived = __hip_atomic_fetch_add(&p.ctr[slot], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    HC_MARK(13);
    if (s_arrived + 1u != (unsigned)nb) return;
    if (tid == 0) __hip_atomic_store(&p.ctr[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __threadfence();
    if (wave >= RG) return;
    const long r = r0 + wave;
    if (r >= p.rows) return;
    const long base = (i0 / kUpTB) * kUpTB;
    const unsigned short* const xr = p.x + r * p.xrow + base;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = bf2f(xr[lane * 4 + j]);
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = r4d_wave_max(m);
    const float sc = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
    const float inv = 1.0f / sc;
    if (p.q) {
        if (lane == 0) p.qs[r * p.srow + base / kUpTB] = sc;
        const uint32_t pk = q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
        *(unsigned*)(p.q + r * p.qrow + base + lane * 4) = (unsigned)pk;
    }
    if (p.rq) hc_rot_group<I8>(v, lane, p.rq + r * p.rqrow + base, p.rqs + r * p.rsrow + base / kUpTB);
    HC_MARK(14);
}

// ------------------------------------------------------------------------------------ the one grid
// Tickets, not block indices, pick the role: a block's first act is an atomic increment of sync[0],
// tickets below `na` run kernel A, the rest kernel B (the native fused form's protocol; its note
// explains why no co-residency is assumed and none can deadlock).
#define SQ8_FUSED_PARAMS                                                                          \
    const unsigned short* __restrict__ h, const float* __restrict__ w, const int8_t* dcodes,      \
        const unsigned short* dscale, const int8_t* dsigns, const int8_t* icodes,                 \
        const unsigned short* iscale, const int8_t* isigns, const int8_t* ucodes,                 \
        const unsigned short* uscale, unsigned short* dbuf, float* scale, unsigned short* inj,    \
        unsigned short* x, unsigned char* q, float* qs, unsigned char* rq, float* rqs,            \
        unsigned int* ctr, unsigned int* sync, long rows, long hrow, long irow, long xrow,        \
        long qrow, long srow, long rqrow, long rsrow, float eps, float wadd, unsigned na,         \
        unsigned nb_all
#define SQ8_FUSED_ARGS                                                                            \
    h, w, dcodes, dscale, dsigns, icodes, iscale, isigns, ucodes, uscale, dbuf, scale, inj, x, q, \
        qs, rq, rqs, ctr, sync, rows, hrow, irow, xrow, qrow, srow, rqrow, rsrow, eps, wadd, na, nb_all

template <int RG, bool I8, class CH>
__device__ __forceinline__ void sq8_fused_body(SQ8_FUSED_PARAMS) {
    if (CH::on) r4d_chain_wait_vec();
    __shared__ unsigned s_ticket;
    if (threadIdx.x == 0)
        s_ticket = __hip_atomic_fetch_add(&sync[0], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    const unsigned tk = s_ticket;
    const HcArgs p{h, w, dcodes, dscale, dsigns, icodes, iscale, isigns, ucodes, uscale, dbuf, scale,
                   inj, x, q, qs, rq, rqs, ctr, sync, rows, hrow, irow, xrow, qrow, srow, rqrow, rsrow,
                   eps, wadd, na, nb_all};
    if (tk < na) {
        sq8_a_body(p, tk % kGxa, tk / kGxa);
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0)
            __hip_atomic_fetch_add(&sync[1], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        HC_MARK(7);
    } else {
        const unsigned b = tk - na;
        sq8_b_body<RG, I8>(p, b % kGxb, b / kGxb);
    }
    if (CH::on) r4d_chain_done();
}

// One row (decode): nine waves a SIMD, as the native fused kernel.
template <bool I8, class CH>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(9, 9)))
void sq8_hc_fused1(SQ8_FUSED_PARAMS, R4dTail) { sq8_fused_body<1, I8, CH>(SQ8_FUSED_ARGS); }

// ------------------------------------------------------------------------------- 2..8 rows, one grid
// The same arithmetic for a decode step of a few rows, every block serving all of them: the weights are read
// once, every rotation is a wave's. 64 A blocks and 64 B blocks (so all of them resident, no second round of
// blocks), 8 waves each.
//
//   A block (ks, rb): K groups g0 .. g0+GPB-1 of the 8192-wide N (GPB of 512), W_down rows rb*RPB .. +RPB.
//     wave m < rows: that row's norm (the whole stream: 8 loads of 16 B a lane, one wave sum), its N for the
//     block's groups, the signed H512 (DPP butterflies, the shuffle form's order), narrowed to bf16 into LDS.
//     Then every wave takes RPW rows of W_down (int8 -> exact bf16 pairs, once) and dots all rows' rotated
//     groups with v_dot2_f32_bf16; one DPP reduce-scatter per row leaves a finished partial on one lane.
//     The inject row rb (rb < 4) is dotted by wave m with the same rotated values (the inject signs equal the
//     down signs in the checkpoint; the kernel compares them and rotates a second time where they differ).
//   B block b: channels b*32 .. +32 of all four streams (128 W_up rows). The K-split partials of every row
//     are added in order (fp32), scaled, SiLU'd and narrowed to bf16 into LDS; each wave takes 16 W_up rows
//     (a half-wave a row, 16 codes a lane), dot2 against d, a 16-lane reduce-scatter, the row scale, the
//     sigmoid; the mean over the four streams' gains is x.
//   The native int8 codes of x are not written: nothing at 2..8 rows reads them (decode digests unchanged).
typedef short hc_s16x2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float hc_dot2(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(hc_s16x2, a), __builtin_bit_cast(hc_s16x2, b), c, false);
}
// Four int8 codes of a word as two bf16 pairs (every int8 is exact in bf16).
__device__ __forceinline__ void hc_i8_pairs(uint32_t w, uint32_t& p0, uint32_t& p1) {
    const uint32_t f0 = __float_as_uint((float)((int32_t)(w << 24) >> 24));
    const uint32_t f1 = __float_as_uint((float)((int32_t)(w << 16) >> 24));
    const uint32_t f2 = __float_as_uint((float)((int32_t)(w << 8) >> 24));
    const uint32_t f3 = __float_as_uint((float)((int32_t)w >> 24));
    p0 = __builtin_amdgcn_perm(f1, f0, 0x07060302u);
    p1 = __builtin_amdgcn_perm(f3, f2, 0x07060302u);
}
// Sixteen weights of a row as eight bf16 pairs. Shifter: SQ8 codes, SQ9 codes (nine bits each, the least significant first, in 18 bytes) or
// plain BF16 values, which have neither a rotation nor row scales. Each code is exact in bf16, so the arithmetic is the same for all.
template <shifter_native::ops::PackedRowEncoding E>
struct HcSixteen {
    static constexpr bool kFloat = E == shifter_native::ops::PackedRowEncoding::BF16, kNine = E == shifter_native::ops::PackedRowEncoding::SQ9;
    static_assert(kFloat || kNine || E == shifter_native::ops::PackedRowEncoding::SQ8);
    static constexpr int kBytes = kFloat ? 32 : kNine ? 18 : 16;
    typedef unsigned four __attribute__((ext_vector_type(4), aligned(1)));
    uint32_t w[kFloat ? 8 : kNine ? 5 : 4];
    // Columns 16 at .. 16 at + 15 of a row of K.
    __device__ __forceinline__ void load(const int8_t* codes, long row, int K, long at) {
        const auto* p = reinterpret_cast<const unsigned char*>(codes) + (row * (K / 16) + at) * kBytes;
        const four v = *reinterpret_cast<const four*>(p);
        w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
        if constexpr (kFloat) {
            const four u = *reinterpret_cast<const four*>(p + 16);
            w[4] = u.x; w[5] = u.y; w[6] = u.z; w[7] = u.w;
        } else if constexpr (kNine) w[4] = *reinterpret_cast<const unsigned short*>(p + 16);
    }
    __device__ __forceinline__ void clear() {
#pragma unroll
        for (auto& v : w) v = 0;
    }
    __device__ __forceinline__ void pairs(uint32_t (&p)[8]) const {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if constexpr (kFloat) p[i] = w[i];
            else if constexpr (kNine) {
                const int bit = 18 * i, index = bit >> 5, shift = bit & 31;
                const uint32_t two = shift > 14 ? __funnelshift_r(w[index], w[index + 1], shift) : w[index] >> shift;
                p[i] = __builtin_amdgcn_perm(__float_as_uint((float)((int32_t)(two << 14) >> 23)), __float_as_uint((float)((int32_t)(two << 23) >> 23)),
                                             0x07060302u);
            } else if (i < 4) hc_i8_pairs(w[i], p[2 * i], p[2 * i + 1]);
        }
    }
};
__device__ __forceinline__ float hc_scale(const unsigned short* scales, long row) { return scales ? bf2f(scales[row]) : 1.0f; }
// Shifter's signed_h512_warp after the signs, with DPP in place of the LDS crossbar (same pairs, same order).
__device__ __forceinline__ void hc_h512(float (&v)[16], int lane) {
#define HC_STAGE(S)                                                                       \
    {                                                                                     \
        const float sg_ = (lane & (S)) ? -1.0f : 1.0f;                                    \
        _Pragma("unroll") for (int i = 0; i < 16; ++i) v[i] = fmaf(v[i], sg_, r4d_xor_lane<S>(v[i])); \
    }
    HC_STAGE(1) HC_STAGE(2) HC_STAGE(4) HC_STAGE(8) HC_STAGE(16)
#undef HC_STAGE
#pragma unroll
    for (int stride = 1; stride < 16; stride *= 2) {
#pragma unroll
        for (int i = 0; i < 16; ++i)
            if (!(i & stride)) { const float a = v[i], b = v[i + stride]; v[i] = a + b; v[i + stride] = a - b; }
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] *= 0.04419417382415922f;
}
// The V per-lane values summed over the lanes (W = 32 or 16): at each distance 1, 2, 4, .. every value is added to
// its partner's, then each lane keeps the half its bit selects. Lane l ends with the sum of value bitrev(l) (over
// log2 V bits); the lanes above V hold copies.
template <int Count, int D, int W, int V>
__device__ __forceinline__ void hc_rs(float (&a)[V], int lane) {
    if constexpr (D < W) {
#pragma unroll
        for (int i = 0; i < Count; ++i) a[i] = a[i] + r4d_xor_lane<D>(a[i]);
        if constexpr (Count > 1) {
            constexpr int half = Count / 2;
            const bool up = (lane & D) != 0;
#pragma unroll
            for (int i = 0; i < half; ++i) a[i] = r4d_pick(up, a[i + half], a[i]);   // by value: an array lvalue here is an indexed scratch read
            hc_rs<half, D * 2, W, V>(a, lane);
        } else {
            hc_rs<1, D * 2, W, V>(a, lane);
        }
    }
}
template <int V>
__device__ __forceinline__ int hc_bitrev(int lane) {
    int r = 0;
#pragma unroll
    for (int k = 0; k < (V == 2 ? 1 : V == 4 ? 2 : 3); ++k) r |= ((lane >> k) & 1) << ((V == 2 ? 1 : V == 4 ? 2 : 3) - 1 - k);
    return r;
}

#ifndef HC_MULTI_ROW_UNROLL
#define HC_MULTI_ROW_UNROLL 1
#endif
template <int MR, int GPB, shifter_native::ops::PackedRowEncoding E>
struct HcMulti {
    using Sixteen = HcSixteen<E>;
    static constexpr bool kRotated = !Sixteen::kFloat;
    static constexpr int KS = 16 / GPB, RPW = 8 / GPB, RPB = 8 * RPW, NRB = kLR / RPB, NA = KS * NRB, NB = kN / 32;
    static constexpr int kSmemBytes = (GPB * MR * 1024) > (MR * 768) ? (GPB * MR * 1024) : (MR * 768);
    static_assert(NA == 64 && NB == 64, "one block a CU for each role");
    static constexpr int TPW = MR > 8 ? MR / 8 : 1;      // rows a wave prepares and finishes: wave, wave + 8

    // Roles are the block index: A blocks come first in a grid, which the hardware starts in order, so every A block
    // is resident before a B block waits on them (and an A block waits on nothing but the launch in front).
    template <class CH>
    static __device__ __forceinline__ void a_role(const HcArgs& p, unsigned tk, unsigned short* smem) {
        unsigned short (*s_rot)[MR][512] = reinterpret_cast<unsigned short (*)[MR][512]>(smem);
        const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
        const unsigned ks = tk / NRB, rb = tk % NRB;
        const unsigned g0 = ks * GPB, c = g0 / 4;
        const int rows = (int)p.rows;
        const bool inj_blk = p.icodes != nullptr && p.inj != nullptr && rb < (unsigned)kHC;
        float* const dpart = reinterpret_cast<float*>(p.dbuf);
        float* const ipart = dpart + (size_t)KS * rows * kLR;
        HC_MARKT(tk, 0);

        // The constants of the model, before the wait on the launch in front: the weight strips (the big ones first),
        // the norm weights and signs; the strips go to exact bf16 pairs while the wait runs.
        Sixteen wq[GPB][RPW], wi[GPB];
#pragma unroll
        for (int jj = 0; jj < GPB; ++jj)
#pragma unroll
            for (int s2 = 0; s2 < RPW; ++s2)
                wq[jj][s2].load(p.dcodes, (long)(rb * RPB + wave * RPW + s2), kHN, (long)(g0 + jj) * 32 + lane);
#pragma unroll
        for (int jj = 0; jj < GPB; ++jj) {
            wi[jj].clear();
            if (inj_blk) wi[jj].load(p.icodes, rb, kHN, (long)(g0 + jj) * 32 + lane);
        }
        float wv[GPB][16];
        int sgn[GPB][16];
        uint4 du[GPB], iu[GPB];
#pragma unroll
        for (int jj = 0; jj < GPB; ++jj) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                wv[jj][i] = p.w[(long)(g0 + jj) * 512 + i * 32 + lane];
                if constexpr (kRotated) sgn[jj][i] = (int)p.dsigns[(long)(g0 + jj) * 512 + i * 32 + lane];
            }
            if constexpr (!kRotated) { du[jj] = iu[jj] = make_uint4(0u, 0u, 0u, 0u); continue; }
            du[jj] = *(const uint4*)(p.dsigns + (long)(g0 + jj) * 512 + lane * 16);
            iu[jj] = inj_blk ? *(const uint4*)(p.isigns + (long)(g0 + jj) * 512 + lane * 16) : du[jj];
        }
        uint32_t wp[GPB][RPW][8];
#pragma unroll
        for (int jj = 0; jj < GPB; ++jj)
#pragma unroll
            for (int s2 = 0; s2 < RPW; ++s2) {
                wq[jj][s2].pairs(wp[jj][s2]);
            }
        bool same = true;
#pragma unroll
        for (int jj = 0; jj < GPB; ++jj)
            same = same && du[jj].x == iu[jj].x && du[jj].y == iu[jj].y && du[jj].z == iu[jj].z && du[jj].w == iu[jj].w;
        same = __all(same);   // the whole wave compares the same 512 signs; the block agrees
        if (CH::on) r4d_chain_wait_vec();

        // This wave's row: the stream (64 values a lane) for the norm, the block's groups for N.
        float nv[TPW][GPB][16];
#pragma unroll
        for (int q = 0; q < TPW; ++q) {
        const int token = wave + 8 * q;
        const bool tok = token < rows;
        const unsigned short* const hp = p.h + (long)(tok ? token : 0) * p.hrow + (long)c * kN;
        uint4 hn[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) hn[j] = *(const uint4*)(hp + (j * 32 + lane) * 8);
        uint32_t gv[GPB][16];
#pragma unroll
        for (int jj = 0; jj < GPB; ++jj)
#pragma unroll
            for (int i = 0; i < 16; ++i) gv[jj][i] = bfw(hp + (long)((g0 + jj) & 3) * 512 + i * 32 + lane);
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t u[4] = {hn[j].x, hn[j].y, hn[j].z, hn[j].w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float lo = __uint_as_float(u[e] << 16), hi = __uint_as_float(u[e] & 0xffff0000u);
                ss = fmaf(lo, lo, ss);
                ss = fmaf(hi, hi, ss);
            }
        }
        ss = r4d_wave_sum(ss);
        const float sc = __frsqrt_rn(ss / (float)kN + p.eps);
        HC_MARKT(tk, 1);
        if (tok && lane == 0 && rb == 0 && (g0 & 3) == 0 && p.scale) p.scale[(long)token * kHcMax + c] = sc;
#pragma unroll
        for (int jj = 0; jj < GPB; ++jj)
#pragma unroll
            for (int i = 0; i < 16; ++i) nv[q][jj][i] = bf2f(f2bf(bfw_f(gv[jj][i]) * sc * (wv[jj][i] + p.wadd)));
        }

        // The inject row's own rotation first, where its signs differ from the down signs (not in the checkpoint).
        if (inj_blk && !same) {
#pragma unroll
            for (int q = 0; q < TPW; ++q)
#pragma unroll
            for (int jj = 0; jj < GPB; ++jj) {
                float v[16];
#pragma unroll
                for (int i = 0; i < 16; ++i) v[i] = nv[q][jj][i] * (float)p.isigns[(long)(g0 + jj) * 512 + i * 32 + lane];
                hc_h512(v, lane);
                if (wave + 8 * q < rows)
#pragma unroll
                    for (int i = 0; i < 16; ++i) s_rot[jj][wave + 8 * q][i * 32 + lane] = f2bf(v[i]);
            }
            __syncthreads();
#pragma unroll
            for (int q = 0; q < TPW; ++q) if (wave + 8 * q < rows) hc_inject_dot(p, ipart, s_rot, wi, ks, rb, rows, wave + 8 * q, lane);
            __syncthreads();
        }
        // The down rotation.
#pragma unroll
        for (int q = 0; q < TPW; ++q)
#pragma unroll
        for (int jj = 0; jj < GPB; ++jj) {
            float v[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) v[i] = kRotated ? nv[q][jj][i] * (float)sgn[jj][i] : nv[q][jj][i];
            if constexpr (kRotated) hc_h512(v, lane);
            if (wave + 8 * q < rows)
#pragma unroll
                for (int i = 0; i < 16; ++i) s_rot[jj][wave + 8 * q][i * 32 + lane] = f2bf(v[i]);
        }
        HC_MARKT(tk, 2);
        __syncthreads();
        HC_MARKT(tk, 3);
#pragma unroll
        for (int q = 0; q < TPW; ++q) if (inj_blk && same && wave + 8 * q < rows) hc_inject_dot(p, ipart, s_rot, wi, ks, rb, rows, wave + 8 * q, lane);

        // Every row's rotated groups against the wave's rows. A real loop: unrolled eight times, the kernel's code (34 KB) is larger
        // than the instruction cache two compute units share, and its waves wait for instructions from the card's memory.
#pragma unroll HC_MULTI_ROW_UNROLL
        for (int m = 0; m < (HC_MULTI_ROW_UNROLL == 1 ? rows : MR); ++m) {
            if (m >= rows) break;
            float a[RPW];
#pragma unroll
            for (int s2 = 0; s2 < RPW; ++s2) a[s2] = 0.0f;
#pragma unroll
            for (int jj = 0; jj < GPB; ++jj) {
                const uint4 n0 = *(const uint4*)&s_rot[jj][m][lane * 16];
                const uint4 n1 = *(const uint4*)&s_rot[jj][m][lane * 16 + 8];
                const uint32_t np[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
#pragma unroll
                for (int pp = 0; pp < 8; ++pp)
#pragma unroll
                    for (int s2 = 0; s2 < RPW; ++s2) a[s2] = hc_dot2(wp[jj][s2][pp], np[pp], a[s2]);
            }
            hc_rs<RPW, 1, 32, RPW>(a, lane);
            if (lane < RPW) dpart[((size_t)ks * rows + m) * kLR + rb * RPB + wave * RPW + hc_bitrev<RPW>(lane)] = a[0];
        }
        HC_MARKT(tk, 4);
    }

    // The inject row (this block's rb) against token `wave`'s rotated groups: one value, the wave's sum.
    static __device__ __forceinline__ void hc_inject_dot(const HcArgs& p, float* ipart, unsigned short (*s_rot)[MR][512],
                                                         const Sixteen (&wi)[GPB], unsigned ks, unsigned rb, int rows,
                                                         int wave, int lane) {
        float a = 0.0f;
#pragma unroll
        for (int jj = 0; jj < GPB; ++jj) {
            uint32_t wp[8];
            wi[jj].pairs(wp);
            const uint4 n0 = *(const uint4*)&s_rot[jj][wave][lane * 16];
            const uint4 n1 = *(const uint4*)&s_rot[jj][wave][lane * 16 + 8];
            const uint32_t np[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
#pragma unroll
            for (int pp = 0; pp < 8; ++pp) a = hc_dot2(wp[pp], np[pp], a);
        }
        a = r4d_wave_sum(a);
        if (lane == 0) ipart[((size_t)ks * rows + wave) * kHC + rb] = a;
    }

    template <class CH>
    static __device__ __forceinline__ void b_role(const HcArgs& p, unsigned b, unsigned short* smem) {
        unsigned short (*s_d)[256] = reinterpret_cast<unsigned short (*)[256]>(smem);
        unsigned short (*s_u)[128] = reinterpret_cast<unsigned short (*)[128]>(smem + MR * 256);
        const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
        const int rows = (int)p.rows;
        const long i0 = (long)b * 32;
        const float* const dpart = reinterpret_cast<const float*>(p.dbuf);
        const float* const ipart = dpart + (size_t)KS * rows * kLR;
        HC_MARKT(NA + b, 8);

        // The constants, before the wait on the launch in front: this lane's W_up strips (half-wave h: rows
        // w*16 + h*8 + s2; lane&15: 16 of the 256 codes), the owner's row scale, the row scales of d, the norm weights.
        const int half = lane >> 4, k16 = lane & 15;
        Sixteen wq[8];
#pragma unroll
        for (int s2 = 0; s2 < 8; ++s2) {
            const int rr = wave * 16 + half * 8 + s2;
            const long j = (long)(rr >> 5) * kN + i0 + (rr & 31);
            wq[s2].load(p.ucodes, j, kLR, k16);
        }
        const int own = hc_bitrev<8>(lane & 7);
        const int orr = wave * 16 + half * 8 + own;
        const float uscl = hc_scale(p.uscale, (long)(orr >> 5) * kN + i0 + (orr & 31));
        const int em = tid >> 5, ei = tid & 31;     // epilogue: token, channel
        float wv[kHC];
#pragma unroll
        for (int c = 0; c < kHC; ++c) wv[c] = p.w[(long)c * kN + i0 + ei];
        const int k4 = (tid & 63) * 4;
        float ds[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) ds[e] = hc_scale(p.dscale, k4 + e);
        if (CH::on) r4d_chain_wait_vec();
        float hv[TPW][kHC];
#pragma unroll
        for (int q = 0; q < TPW; ++q)
#pragma unroll
        for (int c = 0; c < kHC; ++c) hv[q][c] = bf2f(p.h[(long)(em + 8 * q < rows ? em + 8 * q : 0) * p.hrow + (long)c * kN + i0 + ei]);
        uint32_t wp[8][8];
#pragma unroll
        for (int s2 = 0; s2 < 8; ++s2) {
            wq[s2].pairs(wp[s2]);
        }
        HC_MARKT(NA + b, 7);
        hc_role_wait(p.sync, NA, NB);
        HC_MARKT(NA + b, 9);

        // d of every row: the K-split partials added in order, the row scale, the SiLU, to bf16.
        for (int m = tid >> 6; m < rows; m += 4) {
            float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int ks = 0; ks < KS; ++ks) {
                const float4 v = *(const float4*)(dpart + ((size_t)ks * rows + m) * kLR + k4);
                a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
            }
            const uint32_t d0 = f2bf(siluf_(a.x * ds[0] * 0.25f)), d1 = f2bf(siluf_(a.y * ds[1] * 0.25f));
            const uint32_t d2 = f2bf(siluf_(a.z * ds[2] * 0.25f)), d3 = f2bf(siluf_(a.w * ds[3] * 0.25f));
            *(uint2*)&s_d[m][k4] = make_uint2(d0 | (d1 << 16), d2 | (d3 << 16));
        }
        // The inject gains of row b (blocks 0 .. rows-1, one row each).
        if (p.inj != nullptr && p.icodes != nullptr && (int)b < rows && tid < kHC) {
            float a = 0.0f;
#pragma unroll
            for (int ks = 0; ks < KS; ++ks) a += ipart[((size_t)ks * rows + b) * kHC + tid];
            p.inj[(long)b * p.irow + tid] = f2bf(a * hc_scale(p.iscale, tid));
        }
        float scl[TPW][kHC];
#pragma unroll
        for (int q = 0; q < TPW; ++q)
#pragma unroll
        for (int c = 0; c < kHC; ++c) scl[q][c] = p.scale[(long)(em + 8 * q < rows ? em + 8 * q : 0) * kHcMax + c];
        __syncthreads();
        HC_MARKT(NA + b, 10);

        // W_up rows against d.
#pragma unroll HC_MULTI_ROW_UNROLL
        for (int m = 0; m < (HC_MULTI_ROW_UNROLL == 1 ? rows : MR); ++m) {
            if (m >= rows) break;
            const uint4 n0 = *(const uint4*)&s_d[m][k16 * 16];
            const uint4 n1 = *(const uint4*)&s_d[m][k16 * 16 + 8];
            const uint32_t np[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
            float a[8];
#pragma unroll
            for (int s2 = 0; s2 < 8; ++s2) a[s2] = 0.0f;
#pragma unroll
            for (int pp = 0; pp < 8; ++pp)
#pragma unroll
                for (int s2 = 0; s2 < 8; ++s2) a[s2] = hc_dot2(wp[s2][pp], np[pp], a[s2]);
            hc_rs<8, 1, 16, 8>(a, lane);
            if ((lane & 15) < 8) s_u[m][orr] = (unsigned short)f2bf(sigmoidf_(a[0] * uscl));
        }
        __syncthreads();
        HC_MARKT(NA + b, 11);

        // The stream mean of the gains times the normalised input.
#pragma unroll
        for (int q = 0; q < TPW; ++q) if (const int token = em + 8 * q; token < rows) {
            float a = 0.0f;
#pragma unroll
            for (int c = 0; c < kHC; ++c) {
                const float npre = nbf(hv[q][c] * scl[q][c] * (wv[c] + p.wadd));
                a += bf2f(s_u[token][c * 32 + ei]) * npre;
            }
            a *= 0.25f;
            p.x[(long)token * p.xrow + i0 + ei] = f2bf(a);
        }
        HC_MARKT(NA + b, 12);
    }
};

template <int MR, int GPB, class CH, shifter_native::ops::PackedRowEncoding E = shifter_native::ops::PackedRowEncoding::SQ8>
__global__ __launch_bounds__(kThreads) void sq8_hc_multi(SQ8_FUSED_PARAMS, R4dTail) {
    using T = HcMulti<MR, GPB, E>;
    __shared__ __attribute__((aligned(16))) unsigned short smem[T::kSmemBytes / 2];
    const HcArgs p{h, w, dcodes, dscale, dsigns, icodes, iscale, isigns, ucodes, uscale, dbuf, scale,
                   inj, x, q, qs, rq, rqs, ctr, sync, rows, hrow, irow, xrow, qrow, srow, rqrow, rsrow,
                   eps, wadd, na, nb_all};
    const unsigned bx = blockIdx.x;
    if (bx < T::NA) {
        T::template a_role<CH>(p, bx, smem);
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0)
            __hip_atomic_fetch_add(&sync[1], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        HC_MARKT(bx, 5);
    } else {
        T::template b_role<CH>(p, bx - T::NA, smem);
    }
    if (CH::on) r4d_chain_done();
}

// One launch for `rows` rows (the whole step at decode): every row owns its own set of A and B
// blocks, scratch partials, scales and finisher counters, so the grid is simply `rows` copies of
// the one-row grid. A and B blocks of different rows read the same weight slices at about the same
// time, which the L2 serves, so the weights come from DRAM about once for the step. Tickets go to A
// blocks first (`na` of them, rows * kGxa), so the B blocks' wait cannot starve an A block.
template <bool CH>
int emit_piece(RadStream s, const HcArgs& a, unsigned rows) {
    constexpr int RG = 1;
    const unsigned na = kGxa * rows;
    const unsigned nb = kGxb * rows;
    const unsigned grid = na + nb;
    const unsigned lds = RG * kLR * 2;
    int rc;
    if constexpr (CH)
        rc = R4D_EMIT(s, (sq8_hc_fused1<true, r4dchain>), dim3(grid), dim3(kThreads), lds, a.h, a.w,
                      a.dcodes, a.dscale, a.dsigns, a.icodes, a.iscale, a.isigns, a.ucodes, a.uscale,
                      a.dbuf, a.scale, a.inj, a.x, a.q, a.qs, a.rq, a.rqs, a.ctr, a.sync,
                      (long)rows, a.hrow, a.irow, a.xrow, a.qrow, a.srow, a.rqrow, a.rsrow, a.eps,
                      a.wadd, na, nb);
    else
        rc = R4D_EMIT(s, (sq8_hc_fused1<true, R4dUnchained>), dim3(grid), dim3(kThreads), lds, a.h, a.w,
                      a.dcodes, a.dscale, a.dsigns, a.icodes, a.iscale, a.isigns, a.ucodes, a.uscale,
                      a.dbuf, a.scale, a.inj, a.x, a.q, a.qs, a.rq, a.rqs, a.ctr, a.sync,
                      (long)rows, a.hrow, a.irow, a.xrow, a.qrow, a.srow, a.rqrow, a.rsrow, a.eps,
                      a.wadd, na, nb);
    return rc != RAD_OK ? rc : (hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE);
}

#ifndef HC_MULTI_GPB
#define HC_MULTI_GPB 1
#endif
// 2..8 rows in one launch of 64 A and 64 B blocks (HcMulti): no native int8 codes (nothing reads them there). One row too, where a step
// must have the bits of a window's row.
template <bool CH, shifter_native::ops::PackedRowEncoding E = shifter_native::ops::PackedRowEncoding::SQ8>
int emit_multi(RadStream s, const HcArgs& a, unsigned rows) {
    constexpr int GPB = HC_MULTI_GPB;
#define HC_MULTI_EMIT(MRV, C)                                                                                 \
    R4D_EMIT(s, (sq8_hc_multi<MRV, GPB, C, E>), dim3(128), dim3(kThreads), 0, a.h, a.w, a.dcodes, a.dscale,     \
             a.dsigns, a.icodes, a.iscale, a.isigns, a.ucodes, a.uscale, a.dbuf, a.scale, a.inj, a.x, a.q,   \
             a.qs, a.rq, a.rqs, a.ctr, a.sync, (long)rows, a.hrow, a.irow, a.xrow, a.qrow, a.srow, a.rqrow, \
             a.rsrow, a.eps, a.wadd, 64u, 64u)
    int rc;
    if constexpr (CH)
        rc = rows == 1 ? HC_MULTI_EMIT(1, r4dchain) : rows <= 2 ? HC_MULTI_EMIT(2, r4dchain) : rows <= 4 ? HC_MULTI_EMIT(4, r4dchain)
           : rows <= 8 ? HC_MULTI_EMIT(8, r4dchain) : HC_MULTI_EMIT(16, r4dchain);
    else
        rc = rows == 1 ? HC_MULTI_EMIT(1, R4dUnchained) : rows <= 2 ? HC_MULTI_EMIT(2, R4dUnchained) : rows <= 4 ? HC_MULTI_EMIT(4, R4dUnchained)
                                                                   : HC_MULTI_EMIT(8, R4dUnchained);
#undef HC_MULTI_EMIT
    return rc != RAD_OK ? rc : (hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE);
}
}  // namespace
