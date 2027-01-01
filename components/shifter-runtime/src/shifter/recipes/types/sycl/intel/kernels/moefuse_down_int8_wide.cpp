// The down projections and the join of a pass of 9 to 32 rows (scratch layout moefuse::wide): moefuse_down_int8_t64.cpp over the router's work
// list, whose jobs have at most eight tokens. Its arithmetic, so a row's output has the bits it has in a pass of 2 to 8 rows.
// Changed for the width: 288 rows of codes do not fit into a group's local memory beside the sums, so a launch of its own rotates and
// quantises them once for all groups; a thread asks for a unit's codes together with its weights. The work list is in local memory.
#define MOEFUSE_DOWN_THREADS 64
#define MOEFUSE_DOWN_REGISTERS 128
#define MOEFUSE_DOWN_HELPERS_ONLY
#include "moefuse_down_int8.cpp"

namespace moefuse {
namespace {

void rotate_and_quantise(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const u32* aux = d.binding<const u32>(4);
    u32* scratch = d.binding<u32>(7);
    queue.parallel_for(sycl::nd_range<1>(std::size_t(d.constants<Args>().tokens) * 9, 9), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        const u32 pair = u32(item.get_group(0)) * 9 + u32(item.get_local_id(0));
        const bool shared_row = item.get_local_id(0) == 8;
        simd<u32, 512> row;
#pragma unroll
        for (int i = 0; i < 8; ++i) row.template select<64, 1>(64 * i) = es::block_load<u32, 64>(scratch + wide::ACT + pair * FF + 64 * i);
        simd<std::uint8_t, 512> signs;
        load_signs(signs, aux, shared_row ? AUX_SIGN_SD : AUX_SIGN_RD);
        esx::wait(signs.template select<64, 1>(256));        // unused where the input is plain: no load may be left on its way
        simd<float, 512> v = rotate_row(row, signs, shared_row && signs[0] == 2);
        simd<i8, 512> codes;
        const float scale = quantise(v, codes);
        simd<u32, 128> words = codes.template bit_cast_view<u32>();
        es::block_store<u32, 64>(scratch + wide::CODES + pair * (FF / 4), simd<u32, 64>(words.template select<64, 1>(0)));
        es::block_store<u32, 64>(scratch + wide::CODES + pair * (FF / 4) + 64, simd<u32, 64>(words.template select<64, 1>(64)));
        es::block_store<float, 1>(reinterpret_cast<float*>(scratch) + wide::CODE_SCALES + pair, simd<float, 1>(scale), es::properties{es::alignment<4>});
    });
}

constexpr int RC = 8;                                        // tokens of a job
constexpr int WIDE_SUMS = 0, WIDE_WORK = int(wide::PAIRS) * GROUP_ROWS * 4, WIDE_TICKET = WIDE_WORK + int(wide::JOBS * wide::WORK_WORDS) * 4, WIDE_SLM = WIDE_TICKET + 64;
static_assert(WIDE_SLM <= 128 * 1024 && wide::JOBS == 4 * THREADS && wide::WORK_WORDS == 8);

UNIT_INLINE void add_wide(u32 pair, u32 block, simd<int, ROWS> v) {
    const simd<u32, ROWS> at(WIDE_SUMS + (pair * GROUP_ROWS + block * ROWS) * 4, 4);
    es::slm_atomic_update<es::atomic_op::add, int, ROWS>(at, v);
}

// FMT: the routed experts' format in the lane layout; the shared expert is SQ8.
template<int FMT>
void products_and_join(sycl::queue& queue, const shifter_sycl::Dispatch& d) {
    const u32 tokens = d.constants<Args>().tokens;
    const u32* down = d.binding<const u32>(2);
    const u32* shared_down = d.binding<const u32>(3) + SH_DOWN / 4;
    const u32* aux = d.binding<const u32>(4);
    const u32* scratch = d.binding<const u32>(7);
    float* out_rows = d.binding<float>(8);
    if (reinterpret_cast<std::uintptr_t>(shared_down) % 64) throw std::runtime_error("the shared down weights are not on a 64-byte boundary");
    queue.parallel_for(sycl::nd_range<1>(GROUPS * THREADS, THREADS), [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
        es::slm_init<WIDE_SLM>();
        const u32 block0 = u32(item.get_group(0)) * GROUP_BLOCKS, tid = u32(item.get_local_id(0));
        const u32* list = scratch + wide::WORK;
        const simd<u32, 1> count = es::block_load<u32, 1>(scratch + wide::REC_NWORK);
        simd<u32, 32> first = es::block_load<u32, 32>(list);                     // jobs 0 to 3: those of the first units
        const simd<u32, 32> mine = es::block_load<u32, 32>(list + tid * 32);           // four jobs a thread to the local memory
        const u32 units = es::min<u32>(count[0], wide::JOBS) * JOB_UNITS;

        simd<u32, 512> w;                                    // a unit's weights, on their way
        simd<i8, RC * 128> a;                                // and its activation codes
        const auto load_row_codes = [&](int t, u32 pair, u32 it) SYCL_ESIMD_FUNCTION {
            simd<u32, 32> words = es::block_load<u32, 32>(scratch + wide::CODES + pair * (FF / 4) + it * 32);
            a.template select<128, 1>(128 * t) = words.template bit_cast_view<i8>();
        };
        const auto pair_of = [](simd<u32, 8>& job, int t) SYCL_ESIMD_FUNCTION { return (job[2 + t / 2] >> (16 * (t & 1))) & 0xffffu; };
        const auto ask = [&](u32 u, simd<u32, 8>& job) SYCL_ESIMD_FUNCTION {
            const u32 expert = job[0] & (EXPERTS - 1), it = u & 3u;
            load_unit<FMT>(w, down + (std::size_t(expert) * EXPERT_BLOCKS + block0 + ((u / ITERATIONS) & 3u)) * (ITERATIONS * unit_words<FMT>) + it * unit_words<FMT>);
#pragma unroll
            for (int t = 0; t < RC; ++t) if (u32(t) < job[1]) load_row_codes(t, pair_of(job, t), it);
        };
        const auto take = [&]() SYCL_ESIMD_FUNCTION { return es::slm_atomic_update<es::atomic_op::inc, u32, 1>(simd<u32, 1>(u32(WIDE_TICKET)))[0]; };

        const u32 s_block = tid / ITERATIONS, s_it = tid & 3u;     // the shared expert's units: one each for threads 0..15
        const bool shares = tid < u32(JOB_UNITS);
        u32 u = tid - JOB_UNITS;                             // the other threads begin with the first routed units
        simd<u32, 8> job;
        if (shares) {
            // eight columns of dwords by sixteen rows a message, already [column][row]
#pragma unroll
            for (int k = 0; k < 4; ++k)
                w.template select<128, 1>(128 * k) = es::load_2d<u32, 8, ROWS, 1, true, false>(shared_down, FF - 1, D - 1, FF - 1, s_it * 32 + 8 * k, (block0 + s_block) * ROWS);
        } else if (u < units) {
            job = first.template select<8, 1>(8 * (u / JOB_UNITS));
            ask(u, job);
        }

        // ---- the join's inputs, asked for in front of the products: one token's sixteen rows a thread ----
        simd<u32, 8> experts;
        simd<float, 9> coef, act_scales;
        simd<u16, 2 * ROWS> scales[9];
        const auto ask_join = [&](u32 q) SYCL_ESIMD_FUNCTION {
            const u32 token = q / GROUP_BLOCKS, row0 = (block0 + q % GROUP_BLOCKS) * ROWS;
            const auto word = es::properties{es::alignment<4>};
            const float* floats = reinterpret_cast<const float*>(scratch);
            experts = es::block_load<u32, 8>(scratch + wide::REC_SEL + token * 8, word);
            coef = es::block_load<float, 9>(floats + wide::REC_COEF + token * 9, word);
            act_scales = es::block_load<float, 9>(floats + wide::CODE_SCALES + token * 9, word);
            const auto line = [&](u32 base, u32 from) SYCL_ESIMD_FUNCTION {      // a cache line: the rows of two blocks
                return es::block_load<u16, 2 * ROWS>(reinterpret_cast<const u16*>(aux) + base / 2 + from + (row0 & ~31u), word);
            };
#pragma unroll
            for (int r = 0; r < 8; ++r) scales[r] = line(AUX_SC_DOWN, u32(experts[r]) * D);
            scales[8] = line(AUX_SC_SD, 0);
        };
        const u32 parts = tokens * GROUP_BLOCKS;
        if (tid < parts) ask_join(tid);

        es::slm_block_store<u32, 32>(WIDE_WORK + tid * 128, mine);
#pragma unroll 1
        for (u32 pair = tid; pair < tokens * 9; pair += THREADS) es::slm_block_store<u32, 64>(WIDE_SUMS + pair * GROUP_ROWS * 4, simd<u32, 64>(0u));
        if (tid == 0) es::slm_block_store<u32, 1>(WIDE_TICKET, simd<u32, 1>(u32(THREADS - JOB_UNITS)));
        es::barrier();

        const auto next = [&]() SYCL_ESIMD_FUNCTION {
            u = take();
            if (u >= units) return;
            job = es::slm_block_load<u32, 8>(WIDE_WORK + (u / JOB_UNITS) * 32);
            ask(u, job);
        };
        if (shares) {
#pragma unroll 1
            for (u32 token0 = 0; token0 < tokens; token0 += RC) {
#pragma unroll
                for (int t = 0; t < RC; ++t) if (token0 + t < tokens) load_row_codes(t, (token0 + t) * 9 + 8, s_it);
                simd<int, RC * ROWS> acc = 0;
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    simd<i8, RC * 32> ak;
#pragma unroll
                    for (int t = 0; t < RC; ++t) ak.template select<32, 1>(32 * t) = a.template select<32, 1>(128 * t + 32 * s);
                    simd<u32, 128> columns = w.template select<128, 1>(128 * s);
                    acc = xmx::dpas<8, RC, int>(acc, simd<i8, 512>(columns.template bit_cast_view<i8>()), ak);
                }
#pragma unroll
                for (int t = 0; t < RC; ++t)
                    if (token0 + t < tokens) add_wide((token0 + t) * 9 + 8, s_block, acc.template select<ROWS, 1>(ROWS * t));
            }
            next();
        }

        // ---- the routed experts ----
#pragma unroll 1
        while (u < units) {
            const u32 block = (u / ITERATIONS) & 3u;
            simd<u32, 8> now = job;
            simd<int, RC * ROWS> acc = 0;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                simd<i8, RC * 32> ak;
#pragma unroll
                for (int t = 0; t < RC; ++t) ak.template select<32, 1>(32 * t) = a.template select<32, 1>(128 * t + 32 * s);
                acc = xmx::dpas<8, RC, int>(acc, operand<FMT>(w, s), ak);
            }
            next();                                          // the next unit is asked for before this one's sums are stored
#pragma unroll
            for (int t = 0; t < RC; ++t)
                if (u32(t) < now[1]) add_wide(pair_of(now, t), block, acc.template select<ROWS, 1>(ROWS * t));
        }

        // a thread without a unit has not used these: no thread may end with a load on its way
        esx::wait(count); esx::wait(first); esx::wait(mine);
        wait_unit<FMT>(w);
#pragma unroll
        for (int t = 0; t < RC; ++t) esx::wait(a.template select<64, 1>(128 * t));

        // ---- the join: the routes in order, the shared expert last ----
        es::barrier();
#pragma unroll 1
        for (u32 q = tid; q < parts; q += THREADS) {
            if (q != tid) ask_join(q);
            const u32 token = q / GROUP_BLOCKS, block = q % GROUP_BLOCKS;
            simd<int, ROWS> total[9];                        // all asked for before the first is used
#pragma unroll
            for (int r = 0; r < 9; ++r) total[r] = es::slm_block_load<int, ROWS>(WIDE_SUMS + ((token * 9 + r) * GROUP_ROWS + block * ROWS) * 4);
            simd<float, ROWS> sum = 0.0f;
#pragma unroll
            for (int r = 0; r < 9; ++r) {
                const float act_scale = act_scales[r], c = coef[r];
                const simd<u16, ROWS> half = (block & 1u) ? simd<u16, ROWS>(scales[r].template select<ROWS, 1>(ROWS)) : simd<u16, ROWS>(scales[r].template select<ROWS, 1>(0));
                const simd<float, ROWS> scale = scale_floats(half) * act_scale;
                const simd<float, ROWS> value = bf16_round(es::convert<float>(total[r]) * scale);
                sum = bf16_round(sum + bf16_round(value * bf16_round(simd<float, ROWS>(c))));
            }
            es::block_store(out_rows + token * D + (block0 + block) * ROWS, sum);
        }
    });
}

}  // namespace

void down_join_int8_wide(sycl::queue& queue, const shifter_sycl::Dispatch& d, int bits) {
    rotate_and_quantise(queue, d);
    if (bits == 4) products_and_join<4>(queue, d);
    else if (bits == 5) products_and_join<5>(queue, d);
    else if (bits == 6) products_and_join<6>(queue, d);
    else if (bits == 8) products_and_join<8>(queue, d);
    else throw std::invalid_argument("moefuse down: a format without the wide INT8 form");
}

}  // namespace moefuse
