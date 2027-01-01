// The body of one thread of the multi-dispatch launch (hcdense_xmx.cpp: dense_xmx_multi_tiles), kept as one text for its two forms, with and without clocks:
// a shared function gave the ordinary form other machine code. In scope: what dense_xmx_multi_tiles declares, and `it`.
        const u32 wg = u32(it.get_group(2));
        const u32 i = (wg >= s1 ? 1u : 0u) + (wg >= s2 ? 1u : 0u) + (wg >= s3 ? 1u : 0u);
        const u32 gx = wg - pick4(i, 0u, s1, s2, s3), gz = 0, split = u32(it.get_local_id(2));
        const Projection args = pick_projection(i, a0, a1, a2, a3);
        const std::byte* weights = pick4(i, b0.weights, b1.weights, b2.weights, b3.weights);
        const std::byte* scales = pick4(i, b0.scales, b1.scales, b2.scales, b3.scales);
        const float* sourcePairs = pick4(i, b0.sourcePairs, b1.sourcePairs, b2.sourcePairs, b3.sourcePairs);
        const float* actPairs = pick4(i, b0.actPairs, b1.actPairs, b2.actPairs, b3.actPairs);
        float* result = pick4(i, b0.result, b1.result, b2.result, b3.result);
        const u32* rowMap = pick4(i, b0.rowMap, b1.rowMap, b2.rowMap, b3.rowMap);
        if constexpr (CONTROL) {            // a dispatch of control rows: one thread a row, no SLM, no barrier
            if (args.rows <= shifter_sycl::dense::CONTROL_ROWS) {
                // The compiler keeps the four addresses in scratch and loads the selected one ahead of control_row's test of the
                // row: a thread past the last row would end with that load in flight.
                sycl::ext::intel::experimental::esimd::wait(es::simd<std::uint64_t, 1>(reinterpret_cast<std::uint64_t>(sourcePairs)));
                return shifter_sycl::dense::control_row(args, {weights, scales, sourcePairs, actPairs, result, rowMap}, gx, split);
            }
        }
        // The compiler loads the last dispatch's arguments only where they are picked: a thread of another dispatch that leaves at
        // once (past the last row) would end with that load in flight.
        sycl::ext::intel::experimental::esimd::wait(es::simd<std::uint64_t, 1>(reinterpret_cast<std::uint64_t>(b3.weights) ^
                                                                               reinterpret_cast<std::uint64_t>(b3.result) ^ std::uint64_t(a3.rows)));
        constexpr bool PACKED = false;      // no pre-pass for the multi launch
        const half* const packed = nullptr;
#include "dense_xmx_body.inc"
