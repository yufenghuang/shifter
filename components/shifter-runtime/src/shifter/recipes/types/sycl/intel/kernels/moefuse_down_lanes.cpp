// The routed down projection of moefuse_down.cpp reading the LANE layout of the expert bank (D67: one copy of every expert
// bank, in the layout of the native prefill GEMM (kernels/sycl/linear/pquant/moe_prefill_esimd.cpp), serves prefill and decode):
//   moefuse_down_join_t1_lanes               = moefuse_down_join_t1
//   moefuse_down_join_t1_cpu_lanes           = moefuse_down_join_t1_cpu
//   moefuse_down_join_per_token_bf16_lanes   = moefuse_down_join_per_token_bf16
//   moefuse_down_join_b<bits>_{t1,t1_cpu,per_token_bf16}_lanes = the same for any down format and any shared expert format
// Same binding 2 (the bank), same constants, same dispatch counts (128, tokens), same outputs, bit for bit.
//
// Lane layout of the SQ4 down bank (the other formats: moefuse_lane_formats.h): [block of 16 rows][iteration of 128 columns][18 dwords][row in block]. Per 32-column step
// (four steps per iteration) the dwords 4s..4s+3 hold the biased nibbles of the step's eight 4-column fields (field g: nibbles
// of dword g/2, high half of each byte when g is odd; the stored nibble is the two's complement nibble ^ 8, so q + 8), and the
// dword 16 + s/2 holds the 16 state bits of two steps (two per field: bit 0 = b, bit 1 = h).
//
// The original's lane is a column group (32 lanes x 4 columns per 128-column iteration; wave_sum over the lanes). Here a lane is
// a ROW (the 16 rows of the block are the 16 lanes of a sub-group, so one dword load is one 64-byte line), and the reduction
// of the original is reproduced exactly: for every virtual lane l = 8 * step + field there are four independent chains over the
// iterations (acc.c = fma(x, w, acc.c)), the lane's partial is (x + z) + (y + w), and wave_sum's butterfly of 32 lanes is
// the balanced binary tree over l = 0..31 (the sum of lane l and lane l ^ m is commutative), which is evaluated in registers.
#include "moefuse_down_xmx.h"
#include "moefuse_lane_formats.h"
#include "moefuse_access.h"

namespace {

using namespace moefuse;

constexpr u32 RC = 16;
template<int DF> constexpr u32 BLOCK_DWORDS = shifter_lanes::block_bytes(DF, FF) / 4;   // of one 16-row block of the lane layout
constexpr u32 EXPERT_BLOCKS = 2048 / 16;                 // blocks of one expert

// loadRotated: the activations of virtual lane `l` of a pair: element 128n + 4l + j
template<bool PACKED> inline void rotated_at(const u32* scratch, u32 pair, u32 l, u32 n, float (&x)[4]) {
    if constexpr (PACKED) {
        const u32 at = SCR_ACTR + 2 * (pair * 128 + 32 * n + l);
        const u32 px = scratch[at], py = scratch[at + 1];
        x[0] = asf(px << 16); x[1] = asf(px & 0xffff0000u);
        x[2] = asf(py << 16); x[3] = asf(py & 0xffff0000u);
    } else {
        const u32 at = SCR_ACTR + pair * FF + 128 * n + 4 * l;
#pragma unroll
        for (u32 j = 0; j < 4; ++j) x[j] = asf(scratch[at + j]);
    }
}

// The activations of the eight virtual lanes 8 * bl .. 8 * bl + 7 of iteration n (columns 128n + 32bl .. + 31) of a pair: the
// same address for every row of the sub-group, in 16-byte loads.
template<bool PACKED> inline void rotated_step(const u32* scratch, u32 pair, u32 bl, u32 n, float (&x)[32]) {
    if constexpr (PACKED) {
        const auto* p = reinterpret_cast<const sycl::uint4*>(scratch + SCR_ACTR + 2 * (pair * 128 + 32 * n + 8 * bl));
#pragma unroll
        for (u32 k = 0; k < 4; ++k) {
            const sycl::uint4 v = p[k];
            const u32 w[4] = {v.x(), v.y(), v.z(), v.w()};
#pragma unroll
            for (u32 i = 0; i < 2; ++i) {            // word pair (2g, 2g + 1) = field g = 2k + i
                x[8 * k + 4 * i] = asf(w[2 * i] << 16); x[8 * k + 4 * i + 1] = asf(w[2 * i] & 0xffff0000u);
                x[8 * k + 4 * i + 2] = asf(w[2 * i + 1] << 16); x[8 * k + 4 * i + 3] = asf(w[2 * i + 1] & 0xffff0000u);
            }
        }
    } else {
        const auto* p = reinterpret_cast<const sycl::float4*>(scratch + SCR_ACTR + pair * FF + 128 * n + 32 * bl);
#pragma unroll
        for (u32 k = 0; k < 8; ++k) {
            const sycl::float4 v = p[k];
            x[4 * k] = v.x(); x[4 * k + 1] = v.y(); x[4 * k + 2] = v.z(); x[4 * k + 3] = v.w();
        }
    }
}

// The weights of field g of step bl from the words of the step
template<int DF> inline f4 down_weights(const u32* aux, const u32 (&w)[LaneFormat<DF>::WORDS], u32 bl, u32 g) {
    if constexpr (DF == 4) {
        const u32 word = w[g >> 1] >> (4 * (g & 1)), s = (w[4] >> (16 * (bl & 1) + 2 * g)) & 3u;
        const float m = float(2u << (s >> 1)), a = float((s & 1u) << (s >> 1)) - 8.0f * m;   // (q + 8) m + a - 8 m
        return {sycl::fma(float(word & 15u), m, a), sycl::fma(float((word >> 8) & 15u), m, a),
                sycl::fma(float((word >> 16) & 15u), m, a), sycl::fma(float((word >> 24) & 15u), m, a)};
    } else {
        using F = LaneFormat<DF>;
        u32 q[F::QUARTER];
#pragma unroll
        for (u32 i = 0; i < F::QUARTER; ++i) q[i] = w[F::quarter(g >> 2, i)];
        return lane_weights<DF>(aux, AUX_BOOK_D, q, bl, g >> 2, g & 3u);
    }
}

// downRoutedChunk of one routed expert for the 16 rows row0..row0+15 (this work-item: row `lane`)
template<int DF, bool PACKED>
inline float down_routed_lanes(const u32* down, const u32* aux, const u32* scratch, u32 e, u32 pair, u32 row0, u32 lane) {
    const u32* block = down + (std::size_t(e) * EXPERT_BLOCKS + (row0 >> 4)) * BLOCK_DWORDS<DF> + lane;
    float tree[4];
#pragma unroll
    for (u32 bl = 0; bl < 4; ++bl) {
        f4 acc[8];
#pragma unroll
        for (u32 g = 0; g < 8; ++g) acc[g] = {0, 0, 0, 0};
#pragma unroll
        for (u32 n = 0; n < 4; ++n) {
            using F = LaneFormat<DF>;
            const u32* at = block + n * F::DW * 16;
            u32 w[F::WORDS];
#pragma unroll
            for (u32 i = 0; i < F::WORDS; ++i) w[i] = at[F::at(bl, i) * 16];
            float xs[32];
            rotated_step<PACKED>(scratch, pair, bl, n, xs);
#pragma unroll
            for (u32 g = 0; g < 8; ++g) {
                const float* x = xs + 4 * g;
                acc[g] = fma4(f4{x[0], x[1], x[2], x[3]}, down_weights<DF>(aux, w, bl, g), acc[g]);
            }
        }
        float p[8];
#pragma unroll
        for (u32 g = 0; g < 8; ++g) p[g] = (acc[g].x + acc[g].z) + (acc[g].y + acc[g].w);
        tree[bl] = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
    }
    const float sc = scale_at(aux, AUX_SC_DOWN, e * D + row0 + lane);
    return ((tree[0] + tree[1]) + (tree[2] + tree[3])) * sc;
}

// downShared: the shared expert (format S), two rows per wave; the original's 32-lane wave is two virtual lanes (l, l + 16) per work-item
template<int S, bool PACKED>
inline void down_shared_lanes(const sycl::sub_group& sg, const u32* shared_w, const u32* aux, const u32* scratch, float* pbuf,
                              u32 pair, u32 out_pair, u32 row0, u32 r0, u32 lane) {
#pragma unroll
    for (u32 r = 0; r < 2; ++r) {
        float p[2];
#pragma unroll
        for (u32 h = 0; h < 2; ++h) {
            const u32 l = lane + 16 * h;
            f4 acc{0, 0, 0, 0};
#pragma unroll
            for (u32 n = 0; n < 4; ++n) {
                const f4 w = shared_field<S>(shared_w, shared_down(S) + (row0 + r0 + r) * shared_row(S, FF), n, l);
                float x[4];
                rotated_at<PACKED>(scratch, pair, l, n, x);
                acc = fma4(f4{x[0], x[1], x[2], x[3]}, w, acc);
            }
            p[h] = (acc.x + acc.z) + (acc.y + acc.w);
        }
#pragma unroll
        for (u32 m = 1; m < 16; m <<= 1) {
            p[0] = p[0] + sycl::permute_group_by_xor(sg, p[0], m);
            p[1] = p[1] + sycl::permute_group_by_xor(sg, p[1], m);
        }
        const float total = p[0] + p[1];
        const float sc = scale_at(aux, AUX_SC_SD, row0 + r0 + r);
        if (lane == 0) pbuf[out_pair * RC + r0 + r] = total * sc;
    }
}

// DF: the routed format; SF: the shared expert's (0: Args::sharedBits)
template<int DF, int SF, bool PER_TOKEN, bool PACKED, bool SLOT_CPU>
void down_join_lanes(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    constexpr u32 DOWN_TOKENS = PER_TOKEN ? 1 : 8;
    const auto args = d.constants<Args>();
    const u32* down = d.binding<const u32>(2);
    const u32* shared_w = d.binding<const u32>(3);
    const u32* aux = d.binding<const u32>(4);
    u32* scratch = d.binding<u32>(7);
    float* out_rows = d.binding<float>(8);
    const float* cpu = d.binding<const float>(11);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> pbuf_acc(DOWN_TOKENS * 9 * RC, h);
        // 8 sub-groups of 16: one routed expert (path) each; the work-group still covers 16 output rows
        h.parallel_for(shifter_sycl::range(d.groups, 128), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
            const shifter_sycl::Ids id(it);
            const auto sg = it.get_sub_group();
            const u32 tid = id.index, wave = tid / 16, lane = tid & 15;
            const u32 rec = args.routeBase;
            const u32 token = id.gy;
            const u32 row0 = id.gx * RC;
            float* pbuf = &pbuf_acc[0];
            if constexpr (PER_TOKEN) {
                const u32 expert = scratch[rec + REC_SEL + token * 8 + wave];
                pbuf[wave * RC + lane] = down_routed_lanes<DF, PACKED>(down, aux, scratch, expert, token * 9 + wave, row0, lane);
                with_shared<SF>(args.sharedBits, [&]<int S>() {
                    down_shared_lanes<S, PACKED>(sg, shared_w, aux, scratch, pbuf, token * 9 + 8, 8, row0, 2 * wave, lane);
                });
            } else {
                const u32 nd = scratch[rec + REC_NDIST];
                const u32 eN = scratch[rec + REC_DIST + wave];
                const u32 rN = scratch[rec + REC_ROUTES + wave];
                bool cpu_slot = false;
                if constexpr (SLOT_CPU) {
                    if (eN == 0xffffffffu) {
                        cpu_slot = true;
                        pbuf[(rN & 15u) * RC + lane] = cpu[row0 + lane];
                    }
                }
                if (!cpu_slot && wave < nd)
                    pbuf[(rN & 15u) * RC + lane] = down_routed_lanes<DF, PACKED>(down, aux, scratch, eN, rN & 15u, row0, lane);
                with_shared<SF>(args.sharedBits, [&]<int S>() {
                    down_shared_lanes<S, PACKED>(sg, shared_w, aux, scratch, pbuf, 8, 8, row0, 2 * wave, lane);
                });
            }
            sycl::group_barrier(it.get_group());
            if (tid < RC) {
                const u32 t = PER_TOKEN ? token : 0;
                const u32 rr = tid;
                const u32 base = PER_TOKEN ? 0 : t * 9;
                float sum = 0;
#pragma unroll
                for (u32 r = 0; r < 8; ++r) {
                    const float routed = round_bf16(pbuf[(base + r) * RC + rr]);
                    const float term = round_bf16(routed * round_bf16(asf(scratch[rec + REC_COEF + t * 9 + r])));
                    sum = round_bf16(sum + term);
                }
                const float sh = round_bf16(round_bf16(pbuf[(base + 8) * RC + rr]) * round_bf16(asf(scratch[rec + REC_COEF + t * 9 + 8])));
                out_rows[t * D + row0 + rr] = round_bf16(sum + sh);
            }
        });
    });
}

// ---- 9 to 32 tokens (scratch layout moefuse::wide) ----
// A distinct expert's rows are loaded once for all of its tokens; the outputs wait in PART for the join. Every chain and tree is that of
// down_routed_lanes / down_shared_lanes, so a token's output has the bits of the per-token kernel. Grid (16, 8 + jobs), a group being
// 8 subgroups: the shared expert (two rows a subgroup), then one 16-row block of an expert a subgroup.
template<int DF, int SF>
void down_wide(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    using F = LaneFormat<DF>;
    const u32 tokens = d.constants<Args>().tokens, shared_bits = d.constants<Args>().sharedBits;
    const u32* down = d.binding<const u32>(2);
    const u32* shared_w = d.binding<const u32>(3);
    const u32* aux = d.binding<const u32>(4);
    u32* scratch = d.binding<u32>(7);
    namespace ix = sycl::ext::intel::experimental;
    queue.parallel_for(shifter_sycl::range(shifter_sycl::Groups{16, 8 + 8 * tokens, 1}, 128),
                       sycl::ext::oneapi::experimental::properties{ix::grf_size<256>},
                       [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
        const shifter_sycl::Ids id(it);
        const auto sg = it.get_sub_group();
        const u32 wave = id.index / 16, lane = id.index & 15;
        if (id.gy < 8) {
            const u32 row0 = (id.gy * 16 + id.gx) * RC + 2 * wave;
#pragma unroll
            for (u32 r = 0; r < 2; ++r) {
                f4 w[2][4];
                with_shared<SF>(shared_bits, [&]<int S>() {
#pragma unroll
                    for (u32 h = 0; h < 2; ++h)
#pragma unroll
                        for (u32 n = 0; n < 4; ++n)
                            w[h][n] = shared_field<S>(shared_w, shared_down(S) + (row0 + r) * shared_row(S, FF), n, lane + 16 * h);
                });
                const float sc = scale_at(aux, AUX_SC_SD, row0 + r);
#pragma unroll 1
                for (u32 token = 0; token < tokens; ++token) {
                    float p[2];
#pragma unroll
                    for (u32 h = 0; h < 2; ++h) {
                        f4 acc{0, 0, 0, 0};
#pragma unroll
                        for (u32 n = 0; n < 4; ++n) {
                            const u32 at = wide::ACTR + 2 * ((token * 9 + 8) * 128 + 32 * n + lane + 16 * h);
                            const u32 px = scratch[at], py = scratch[at + 1];
                            acc = fma4(f4{asf(px << 16), asf(px & 0xffff0000u), asf(py << 16), asf(py & 0xffff0000u)}, w[h][n], acc);
                        }
                        p[h] = (acc.x + acc.z) + (acc.y + acc.w);
                    }
#pragma unroll
                    for (u32 m = 1; m < 16; m <<= 1) {
                        p[0] = p[0] + sycl::permute_group_by_xor(sg, p[0], m);
                        p[1] = p[1] + sycl::permute_group_by_xor(sg, p[1], m);
                    }
                    if (lane == 0) scratch[wide::PART + (token * 9 + 8) * D + row0 + r] = asu((p[0] + p[1]) * sc);
                }
            }
            return;
        }
        const u32 slot = id.gy - 8;
        if (slot >= scratch[wide::REC_NDIST]) return;
        const u32 e = scratch[wide::REC_DIST + slot], blk = id.gx * 8 + wave;
        const u32* block = down + (std::size_t(e) * EXPERT_BLOCKS + blk) * BLOCK_DWORDS<DF> + lane;
        u32 words[4][F::DW];
#pragma unroll
        for (u32 n = 0; n < 4; ++n)
#pragma unroll
            for (u32 i = 0; i < F::DW; ++i) words[n][i] = block[(n * F::DW + i) * 16];
        const float sc = scale_at(aux, AUX_SC_DOWN, e * D + blk * 16 + lane);
        constexpr u32 TOGETHER = 2;                 // tokens per decode of the weights: their accumulators are 32 registers each
        u32 left = scratch[wide::REC_MASK + slot];
        while (left != 0) {
            u32 pair[TOGETHER];
            bool live[TOGETHER];
#pragma unroll
            for (u32 t = 0; t < TOGETHER; ++t) {
                live[t] = left != 0;
                const u32 token = live[t] ? u32(sycl::ctz(left)) : 0u;
                pair[t] = live[t] ? token * 9 + wide::route(scratch, slot, token) : pair[0];
                left &= left - (live[t] ? 1u : 0u);
            }
            float tree[TOGETHER][4];
#pragma unroll
            for (u32 bl = 0; bl < 4; ++bl) {
                f4 acc[TOGETHER][8];
#pragma unroll
                for (u32 t = 0; t < TOGETHER; ++t)
#pragma unroll
                    for (u32 g = 0; g < 8; ++g) acc[t][g] = {0, 0, 0, 0};
#pragma unroll
                for (u32 n = 0; n < 4; ++n) {
                    u32 step[F::WORDS];
#pragma unroll
                    for (u32 i = 0; i < F::WORDS; ++i) step[i] = words[n][F::at(bl, i)];
                    sycl::uint4 xs[TOGETHER][4];
#pragma unroll
                    for (u32 t = 0; t < TOGETHER; ++t)
#pragma unroll
                        for (u32 k = 0; k < 4; ++k)
                            xs[t][k] = reinterpret_cast<const sycl::uint4*>(scratch + wide::ACTR + 2 * (pair[t] * 128 + 32 * n + 8 * bl))[k];
#pragma unroll
                    for (u32 g = 0; g < 8; ++g) {
                        const f4 w = down_weights<DF>(aux, step, bl, g);
#pragma unroll
                        for (u32 t = 0; t < TOGETHER; ++t) {
                            const sycl::uint4 v = xs[t][g >> 1];
                            const u32 lo = (g & 1) ? v.z() : v.x(), hi = (g & 1) ? v.w() : v.y();
                            acc[t][g] = fma4(f4{asf(lo << 16), asf(lo & 0xffff0000u), asf(hi << 16), asf(hi & 0xffff0000u)}, w, acc[t][g]);
                        }
                    }
                }
#pragma unroll
                for (u32 t = 0; t < TOGETHER; ++t) {
                    float p[8];
#pragma unroll
                    for (u32 g = 0; g < 8; ++g) p[g] = (acc[t][g].x + acc[t][g].z) + (acc[t][g].y + acc[t][g].w);
                    tree[t][bl] = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
                }
            }
#pragma unroll
            for (u32 t = 0; t < TOGETHER; ++t)
                if (live[t])
                    scratch[wide::PART + pair[t] * D + blk * 16 + lane] = asu(((tree[t][0] + tree[t][1]) + (tree[t][2] + tree[t][3])) * sc);
        }
    });
}

void join_wide(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const u32 tokens = d.constants<Args>().tokens;
    const float* scratch = d.binding<const float>(7);
    float* out_rows = d.binding<float>(8);
    queue.parallel_for(shifter_sycl::range(shifter_sycl::Groups{D / 128, tokens, 1}, 128), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
        const shifter_sycl::Ids id(it);
        const u32 t = id.gy, row = id.gx * 128 + id.index;
        float sum = 0;
#pragma unroll
        for (u32 r = 0; r < 8; ++r) {
            const float routed = round_bf16(scratch[wide::PART + (t * 9 + r) * D + row]);
            sum = round_bf16(sum + round_bf16(routed * round_bf16(scratch[wide::REC_COEF + t * 9 + r])));
        }
        const float sh = round_bf16(round_bf16(scratch[wide::PART + (t * 9 + 8) * D + row]) * round_bf16(scratch[wide::REC_COEF + t * 9 + 8]));
        out_rows[t * D + row] = round_bf16(sum + sh);
    });
}

// one to eight tokens, or the wide kernels
template<int DF, int SF>
void down_join_tokens(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    if (d.constants<Args>().tokens <= 8) return down_join_lanes<DF, SF, true, true, false>(queue, d);
    down_wide<DF, SF>(queue, d);
    join_wide(queue, d);
}

}  // namespace

SHIFTER_SYCL_KERNEL(moefuse_down_join_t1_lanes) { down_join_lanes<4, 8, false, false, false>(queue, d); }
SHIFTER_SYCL_KERNEL(moefuse_down_join_t1_cpu_lanes) { down_join_lanes<4, 8, false, false, true>(queue, d); }
// SQ4 down with the SQ8 shared expert: one to eight rows on the XMX engines (moefuse_down_xmx.cpp). One row too, though the FMA kernel
// above is about 1 us a layer faster there: the two add in different orders, and a verification window must equal single steps (with a drafter
// loaded; ordinary decoding has its own kernel). SHIFTER_SYCL_MOE_DOWN=scalar: FMA only.
SHIFTER_SYCL_KERNEL(moefuse_down_join_per_token_bf16_lanes) {
    if (!moefuse::down_xmx_enabled() || !moefuse::down_join_xmx(queue, d, true))
        down_join_tokens<4, 8>(queue, d);
}

// the form that takes a link (moefuse_down_int8.cpp, LINKED): 16 threads a group ask for a shared unit (2 KB) or a routed one, all for two more
static const shifter_sycl::RegisterLinkUse down_join_link{"moefuse_down_join_per_token_bf16_lanes", [](const shifter_sycl::Dispatch& d) {
    const auto& form = moefuse::down_form();
    const u32 rows = d.constants<Args>().tokens, groups = moefuse::kDownInt8Groups;
    if (!form.links() || !(d.constants<Args>().flags & moefuse::ROTATE_HERE) || rows < 2 || rows > 8 || !moefuse::down_xmx_enabled()) return shifter_sycl::LinkUse{};
    return shifter_sycl::LinkUse{groups, true, groups * (15 * 2048 + 16 * 1152 + 31 * 2 * 1152), 32, moefuse::kDownInt8Slm, 128, groups};
}};

static const shifter_sycl::RegisterAccess down_join_lanes_access{
    "moefuse_down_join_per_token_bf16_lanes", [](const shifter_sycl::Dispatch& d, shifter_sycl::KernelAccess& out) {
        if (!moefuse::access::down_join(d, moefuse::down_xmx_enabled(), out)) return false;
        const auto& form = moefuse::down_form();
        const std::uint32_t rows = d.constants<Args>().tokens;
        if (!form.blocks || rows < 2 || !moefuse::down_xmx_enabled()) return true;
        const std::uint32_t threads = form.int8 ? std::uint32_t(form.threads) : 8u * form.blocks;
        out.shape = {128u / form.blocks, threads, form.int8 ? moefuse::kDownInt8Slm : 128u * 1024u, std::uint32_t(form.registers)};
        // rotated here: the gate/up output is read; the rotated rows in the scratch are neither read nor written
        if (form.rotate && (d.constants<Args>().flags & moefuse::ROTATE_HERE)) {
            if (moefuse::down_forms() == 1)
                std::erase_if(out.ranges, [&](const auto& r) { return r.at == d.binding<const std::byte>(7) + moefuse::SCR_ACTR * 4; });
            out.ranges.push_back(shifter_sycl::access::reads(d, 7, moefuse::SCR_ACT * 4, std::uint64_t(rows) * 9 * moefuse::FF * 4));
        }
        return true;
    }};

// A format's per-token kernel: the INT8 form where it exists (sharedBits: the shared expert's format), else the FMA kernels.
template<int DF>
static void down_join_format(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const auto args = d.constants<Args>();
    const bool int8 = moefuse::down_int8_format(DF, args.sharedBits), rotate = args.flags & moefuse::ROTATE_HERE;
    if (int8 && args.tokens <= 8) moefuse::down_join_int8_format(queue, d, rotate, DF);
    else if (int8 && args.tokens <= moefuse::wide::TOKENS && rotate) moefuse::down_join_int8_wide(queue, d, DF);
    else down_join_tokens<DF, 0>(queue, d);
}
template<int DF>
static bool down_format_access(const shifter_sycl::Dispatch& d, shifter_sycl::KernelAccess& out) {
    const auto args = d.constants<Args>();
    const bool int8 = args.tokens <= 8 && moefuse::down_int8_format(DF, args.sharedBits);
    if (!moefuse::access::down_join(d, int8, out)) return false;
    if (!int8) return true;
    out.shape = {moefuse::kDownInt8Groups, 64, moefuse::kDownInt8Slm, 128};
    if (args.flags & moefuse::ROTATE_HERE) {                 // as in the access of moefuse_down_join_per_token_bf16_lanes
        std::erase_if(out.ranges, [&](const auto& r) { return r.at == d.binding<const std::byte>(7) + moefuse::SCR_ACTR * 4; });
        out.ranges.push_back(shifter_sycl::access::reads(d, 7, moefuse::SCR_ACT * 4, std::uint64_t(args.tokens) * 9 * moefuse::FF * 4));
    }
    return true;
}

#define DOWN_FORMAT(DF)                                                                                                         \
    SHIFTER_SYCL_KERNEL(moefuse_down_join_b##DF##_t1_lanes) { down_join_lanes<DF, 0, false, false, false>(queue, d); }           \
    SHIFTER_SYCL_KERNEL(moefuse_down_join_b##DF##_t1_cpu_lanes) { down_join_lanes<DF, 0, false, false, true>(queue, d); }        \
    SHIFTER_SYCL_KERNEL(moefuse_down_join_b##DF##_per_token_bf16_lanes) { down_join_format<DF>(queue, d); } \
    static const shifter_sycl::RegisterAccess down_join_b##DF##_access{"moefuse_down_join_b" #DF "_per_token_bf16_lanes", &down_format_access<DF>};
DOWN_FORMAT(4)
DOWN_FORMAT(5)
DOWN_FORMAT(6)
DOWN_FORMAT(8)
DOWN_FORMAT(14)
DOWN_FORMAT(17)
