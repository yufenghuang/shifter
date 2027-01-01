// The body of one dense_xmx work-group thread, shared by the single-dispatch kernel and the multi-dispatch launch (hcdense_xmx.cpp).
// TILES (1 for up to 8 tokens, else ceil(tokens / 8)) activation tiles of 8 tokens use one load of the weights; a token's sum does not depend on the
// tokens beside it, so its bits are those of a narrower pass.
// In scope: BITS, TILES, args (Projection), weights, scales, sourcePairs, actPairs, result, rowMap, gx, gz, split. Kept as one text so that
// the single kernel's code is what it was: restructuring it into a function cost 1.3 ms per decode step.
// DENSE_OUTPUT_ROW: the output place of the rows, `outRow` unless the including kernel scatters listed rows (screened_head.cpp).
#ifndef DENSE_OUTPUT_ROW
#define DENSE_OUTPUT_ROW outRow
#define DENSE_OUTPUT_ROW_OWN
#endif
        const VU lane(0, 1);
        auto physical_row = [&](const VU& r) SYCL_ESIMD_FUNCTION -> VU {
            if (args.mappedRows == 1) return es::gather<u32, 16>(rowMap, VU(r * 4u));
            return VU(args.rowOffset + r);
        };
        const u32 rowFirst = gz * 32768 + gx * 16;
        // the last 32,768-row slice is launched with a full slice of groups: those past the last row leave at once (the whole group, before the barrier)
        if (rowFirst >= args.rows) return;
        const VU row = VU(rowFirst + lane);
        const VU physical = physical_row(pick(row < args.rows, row, VU(0)));
        const VU rowBase = VU(physical * args.rowStride);
        const u32 columns = args.columns, last = args.tokens - 1;
        // a thread that writes outputs requests its rows' scales now: they depend on no sum, so the load runs beside the weights'
        VU scaleLo(0), scaleHi(0), scaleBit(0);
        if constexpr (BITS != 16) {
            if (split < args.tokens) {
                const es::simd_mask<16> present = row < args.rows;
                // low_bits(scales, physicalRow * scaleStride * 8, 16): the bf16 at byte physicalRow * scaleStride
                const VU at = physical * args.scaleStride;
                scaleLo = es::gather<u32, 16>(reinterpret_cast<const u32*>(scales), VU((at >> 2) * 4u), present);
                // the dword of the field's second byte (the next one only if the field crosses): never past the scale table
                scaleHi = es::gather<u32, 16>(reinterpret_cast<const u32*>(scales), VU(((at + 1u) >> 2) * 4u), present);
                scaleBit = (at & 3u) * 8u;
            }
        }
        const float* activations = BITS == 16 || (BITS == 9 && !args.usesSigns) ? sourcePairs : actPairs;
        using E = std::conditional_t<BITS == 8 && shifter_sycl::dense::DENSE_BF16 && !PACKED, sycl::ext::oneapi::bfloat16, half>;
        auto activation = [&](u32 k0, u32 j) SYCL_ESIMD_FUNCTION {
            if constexpr (PACKED) {                // converted by the pre-pass (pack_activations)
                return es::block_load<half, 128>(packed + (std::size_t(j) * (columns / 16) + k0 / 16) * 128);
            } else {
                // One 2D load of the tile's eight rows, not one load a row: with 16 message tokens the rows' loads took the tokens of
                // the row scales' and the first DPAS waited for those. Rows past the last token read as zeros; no token takes them.
                es::simd<float, 128> x = sycl::ext::intel::experimental::esimd::lsc_load_2d<float, 16, 8>(
                    activations, columns * 4 - 1, args.tokens - 1, columns * 4 - 1, int(k0), int(8 * j));
                es::simd<E, 128> a;
#pragma unroll
                for (u32 m = 0; m < 8; ++m) {
                    const VF values = x.template select<16, 1>(m * 16);
                    if constexpr (BITS == 16) a.template select<16, 1>(m * 16) = to_half(round_bf16_v(values));
                    else if constexpr (std::is_same_v<E, half>) a.template select<16, 1>(m * 16) = to_half(values);
                    else a.template select<16, 1>(m * 16) = es::simd<E, 16>(values);
                }
                return a;
            }
        };
        es::simd<float, 128> acc[TILES];
#pragma unroll
        for (u32 j = 0; j < TILES; ++j) acc[j] = 0.0f;
        if constexpr (BITS == 6) {
            for (u32 k = split * 64; k < columns; k += D_SPLITS * 64) {
                // 52 bytes of the row per 64 columns: 13 dwords
                VU w[13];
                const VU at = VU(rowBase + (k / 64) * 52);
                es::simd<u32, 64> p0 = es::gather<u32, 64, 4>(reinterpret_cast<const u32*>(weights), at);
                es::simd<u32, 64> p1 = es::gather<u32, 64, 4>(reinterpret_cast<const u32*>(weights), VU(at + 16));
                es::simd<u32, 64> p2 = es::gather<u32, 64, 4>(reinterpret_cast<const u32*>(weights), VU(at + 32));
#pragma unroll
                for (u32 e = 0; e < 4; ++e) {
                    w[e] = p0.template select<16, 1>(e * 16);
                    w[4 + e] = p1.template select<16, 1>(e * 16);
                    w[8 + e] = p2.template select<16, 1>(e * 16);
                }
                w[12] = es::gather<u32, 16>(reinterpret_cast<const u32*>(weights), VU(at + 48));
#pragma unroll
                for (u32 t = 0; t < 4; ++t) {
                    const auto first = activation(k + t * 16, 0);       // loads while the weights are decoded
                    es::simd<half, 256> b;
                    const u32 blockBit = 208 * (t >> 1);
#pragma unroll
                    for (u32 jj = 0; jj < 4; ++jj) {
                        const u32 j = 4 * (t & 1) + jj;
                        const u32 P = blockBit + 24 * j, S = blockBit + 192 + 2 * j;
                        const VU word = (P & 31) == 0 ? w[P / 32] : VU((w[P / 32] >> (P & 31)) | (w[P / 32 + 1] << (32 - (P & 31))));
                        const VU state = (w[S / 32] >> (S & 31)) & 3u;
                        const es::simd<i32, 16> offset = es::simd<i32, 16>(state & 1u) << (state >> 1);
                        const es::simd<i32, 16> up = es::simd<i32, 16>(state >> 1) + 1;
#pragma unroll
                        for (u32 i = 0; i < 4; ++i) {
                            const es::simd<i32, 16> field = es::simd<i32, 16>(word << (26 - 6 * i)) >> 26;
                            const es::simd<i32, 16> value = (field << up) + offset;
                            VH h = value;
                            b.template select<16, 2>(((4 * jj + i) / 2) * 32 + ((4 * jj + i) & 1)) = h;
                        }
                    }
#pragma unroll
                    for (u32 j = 0; j < TILES; ++j) acc[j] = xmx::dpas<8, 8, float>(acc[j], b, j == 0 ? first : activation(k + t * 16, j));
                }
            }
        } else if constexpr (BITS == 4 || BITS == 5 || BITS == 9) {
            // 64 columns of a row, a whole number of dwords: SQ4 and SQ5 as two blocks of 32 codes and two state bytes, SQ9 as signed
            // 9-bit fields (expanded to fp16, exact)
            constexpr u32 WORDS = BITS == 9 ? 18 : 2 * BITS + 1, REST = WORDS % 8;
            for (u32 k = split * 64; k < columns; k += D_SPLITS * 64) {
                es::simd<u32, WORDS * 16> w;
                const VU at = VU(rowBase + (k / 64) * (WORDS * 4));
                const u32* rows = reinterpret_cast<const u32*>(weights);
#pragma unroll
                for (u32 e = 0; e < WORDS / 8; ++e)
                    w.template select<128, 1>(e * 128) = es::gather<u32, 128, 8>(rows, VU(at + 32 * e));
                w.template select<REST * 16, 1>((WORDS - REST) * 16) = es::gather<u32, REST * 16, REST>(rows, VU(at + 4 * (WORDS - REST)));
                const auto word = [&](u32 bit) SYCL_ESIMD_FUNCTION -> VU {         // the bits from `bit` on, 32 of them or up to the last word
                    const u32 e = bit >> 5, shift = bit & 31u;
                    VU x = w.template select<16, 1>(e * 16);
                    if (shift == 0) return x;
                    x >>= shift;
                    if (e + 1 < WORDS) x |= VU(w.template select<16, 1>((e + 1) * 16) << (32 - shift));
                    return x;
                };
#pragma unroll
                for (u32 t = 0; t < 4; ++t) {
                    const auto first = activation(k + t * 16, 0);       // loads while the weights are decoded
                    es::simd<half, 256> b;
#pragma unroll
                    for (u32 f = 0; f < 4; ++f) {
                        const u32 block = (4 * BITS + 2) * 8 * (t >> 1), j = 4 * (t & 1) + f;
                        VU x;
                        if constexpr (BITS != 9) x = sq_weights<BITS, VU>(sq_spread<BITS, VU>(word(block + 4 * BITS * j)), word(block + 32 * BITS + 2 * j));
#pragma unroll
                        for (u32 i = 0; i < 4; ++i) {
                            es::simd<i32, 16> value;
                            if constexpr (BITS == 9) value = es::simd<i32, 16>(VU(word(9 * (16 * t + 4 * f + i)) << 23)) >> 23;
                            else value = es::simd<i32, 16>(VU(x << (24 - 8 * i))) >> 24;
                            VH h = value;
                            b.template select<16, 2>(((4 * f + i) / 2) * 32 + ((4 * f + i) & 1)) = h;
                        }
                    }
#pragma unroll
                    for (u32 j = 0; j < TILES; ++j) acc[j] = xmx::dpas<8, 8, float>(acc[j], b, j == 0 ? first : activation(k + t * 16, j));
                }
            }
        } else if constexpr (BITS == 16) {
            for (u32 k = split * 32; k < columns; k += D_SPLITS * 32) {
#pragma unroll
                for (u32 t = 0; t < 2; ++t) {
                    es::simd<u32, 128> raw = es::gather<u32, 128, 8>(reinterpret_cast<const u32*>(weights), VU(rowBase + 2 * k + 32 * t));
                    const auto first = activation(k + t * 16, 0);       // loads while the weights are decoded
                    es::simd<half, 256> b;
#pragma unroll
                    for (u32 w = 0; w < 8; ++w) bf16_b_pair(b, w, raw.template select<16, 1>(w * 16));
#pragma unroll
                    for (u32 j = 0; j < TILES; ++j) acc[j] = xmx::dpas<8, 8, float>(acc[j], b, j == 0 ? first : activation(k + t * 16, j));
                }
            }
        } else if (split * 32 < columns) {
            // The next step's weights are asked for before this step's DPAS and are in flight beside it.
            const auto step_weights = [&](u32 k) SYCL_ESIMD_FUNCTION {
                return es::gather<u32, 128, 8>(reinterpret_cast<const u32*>(weights), VU(rowBase + k));
            };
            es::simd<u32, 128> raw = step_weights(split * 32), next(0u);
            for (u32 k = split * 32;;) {
                const u32 ahead = k + D_SPLITS * 32;
                const bool more = ahead < columns;
                if (more) next = step_weights(ahead);
#pragma unroll
                for (u32 t = 0; t < 2; ++t) {
                    const auto first = activation(k + t * 16, 0);       // loads while the weights are decoded
                    const auto b = shifter_sycl::dense::int8_b<E>(raw.template select<64, 1>(t * 64));
#pragma unroll
                    for (u32 j = 0; j < TILES; ++j) acc[j] = xmx::dpas<8, 8, float>(acc[j], b, j == 0 ? first : activation(k + t * 16, j));
                }
                if (!more) break;
                raw = next;
                k = ahead;
            }
            // nothing is in flight here; the wait says so on every path (no thread may end with a load outstanding)
            sycl::ext::intel::experimental::esimd::wait(next);
        }
        // The row scales' loads are needed only for the outputs: waited for here, behind the sums (no thread may end with them in flight).
        if constexpr (BITS != 16) {
            sycl::ext::intel::experimental::esimd::wait(scaleLo);
            sycl::ext::intel::experimental::esimd::wait(scaleHi);
        }
#pragma unroll
        for (u32 j = 0; j < TILES; ++j) es::slm_block_store<float, 128>((j * D_SPLITS + split) * 512, acc[j]);
        es::barrier();
#pragma unroll
        for (u32 part = 0; part < (TILES > 2 ? 2u : 1u); ++part) {
            const u32 token = split + part * D_SPLITS;
            if (token < args.tokens) {
                VF total(0.0f);
#pragma unroll
                for (u32 s = 0; s < D_SPLITS; ++s) total += es::slm_block_load<float, 16>(((token >> 3) * D_SPLITS + s) * 512 + (token & 7u) * 64);
                const VU outRow = VU(rowFirst + lane);
                const es::simd_mask<16> active = outRow < args.rows;
                const VU index = VU(token * (args.outputStride != 0 ? args.outputStride : args.rows) + args.outputOffset + DENSE_OUTPUT_ROW);
                VF value;
                if constexpr (BITS == 16) {
                    value = round_bf16_v(total);
                } else {
                    VU field = scaleLo >> scaleBit;
                    field.merge(VU(field | (scaleHi << (32u - scaleBit))), scaleBit + 16u > 32u);
                    value = total * vf(VU((field & 0xffffu) << 16));
                }
                es::scatter(result, VU(index * 4u), value, active);
            }
        }
#ifdef DENSE_OUTPUT_ROW_OWN
#undef DENSE_OUTPUT_ROW
#undef DENSE_OUTPUT_ROW_OWN
#endif
