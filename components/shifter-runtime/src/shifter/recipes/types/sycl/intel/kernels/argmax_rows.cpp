// argmax_rows: the first index of the largest logit of every row, and that logit's share of the row's softmax.
#include "../kernel.h"
#include "misc_access.h"

namespace {

struct ArgmaxGeometry { std::uint32_t rows, vocab, chunks; };

// reduceBest of the original: a 256-entry tree in shared memory, the lower index wins ties.
inline void reduce_best(const sycl::nd_item<3>& it, float* values, std::uint32_t* indices, std::uint32_t lane) {
    sycl::group_barrier(it.get_group());
#pragma unroll
    for (std::uint32_t step = 128; step > 0; step >>= 1) {
        if (lane < step) {
            const float other = values[lane + step];
            const std::uint32_t other_index = indices[lane + step];
            if (other > values[lane] || (other == values[lane] && other_index < indices[lane])) {
                values[lane] = other;
                indices[lane] = other_index;
            }
        }
        sycl::group_barrier(it.get_group());
    }
}

}  // namespace

SHIFTER_SYCL_KERNEL(argmax_partial) {
    const auto args = d.constants<ArgmaxGeometry>();
    const float* logits = d.binding<const float>(0);
    float* partial_value = d.binding<float>(1);
    std::uint32_t* partial_index = d.binding<std::uint32_t>(2);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> values(256, h);
        sycl::local_accessor<std::uint32_t, 1> indices(256, h);
        h.parallel_for(shifter_sycl::range(d.groups, 256), [=](sycl::nd_item<3> it) {
            const shifter_sycl::Ids id(it);
            const std::uint32_t row = id.gy, chunk = id.gx, lane = id.index;
            const std::uint32_t size = (args.vocab + args.chunks - 1) / args.chunks;
            const std::uint32_t begin = chunk * size, end = sycl::min(args.vocab, begin + size);
            float best = -3.0e38f;
            std::uint32_t best_index = 0xffffffffu;
            for (std::uint32_t i = begin + lane; i < end; i += 256) {
                const float value = logits[row * args.vocab + i];
                if (value > best) { best = value; best_index = i; }
            }
            float* v = &values[0];
            std::uint32_t* x = &indices[0];
            v[lane] = best;
            x[lane] = best_index;
            reduce_best(it, v, x, lane);
            if (lane == 0) {
                partial_value[row * args.chunks + chunk] = v[0];
                partial_index[row * args.chunks + chunk] = x[0];
            }
        });
    });
}

SHIFTER_SYCL_KERNEL(argmax_final) {
    const auto args = d.constants<ArgmaxGeometry>();
    const float* partial_value = d.binding<const float>(1);
    const std::uint32_t* partial_index = d.binding<const std::uint32_t>(2);
    std::uint32_t* chosen = d.binding<std::uint32_t>(3);
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> values(256, h);
        sycl::local_accessor<std::uint32_t, 1> indices(256, h);
        h.parallel_for(shifter_sycl::range(d.groups, 256), [=](sycl::nd_item<3> it) {
            const shifter_sycl::Ids id(it);
            const std::uint32_t row = id.gx, lane = id.index;
            float best = -3.0e38f;
            std::uint32_t best_index = 0xffffffffu;
            if (lane < args.chunks) {
                best = partial_value[row * args.chunks + lane];
                best_index = partial_index[row * args.chunks + lane];
            }
            float* v = &values[0];
            std::uint32_t* x = &indices[0];
            v[lane] = best;
            x[lane] = best_index;
            reduce_best(it, v, x, lane);
            if (lane == 0) chosen[row] = x[0];
        });
    });
}

// In the two below every thread reads, lanes past the end too, and sums with its sub-group: none may end with a load on its way (rule 7).

// ---- grid (chunks, rows) x 256, behind argmax_partial: 4 the sum of exp(x - best) over each chunk, whose best score 1 holds.
SHIFTER_SYCL_KERNEL(argmax_share_partial) {
    const auto args = d.constants<ArgmaxGeometry>();
    const float* logits = d.binding<const float>(0);
    const float* partial_value = d.binding<const float>(1);
    float* sums = d.binding<float>(4);
    const std::uint32_t vocab = args.vocab, chunks = args.chunks;
    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> held(8, h);
        h.parallel_for(shifter_sycl::range(d.groups, 256), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const shifter_sycl::Ids id(it);
            const auto sg = it.get_sub_group();
            const std::uint32_t row = id.gy, chunk = id.gx, wave = id.index >> 5, lane = id.index & 31, size = (vocab + chunks - 1) / chunks;
            const std::uint32_t begin = chunk * size, end = sycl::min(vocab, begin + size);
            const float best = partial_value[row * chunks + chunk];
            float sum = 0;
            for (std::uint32_t step = 0; step < size; step += 256) {
                const std::uint32_t i = begin + step + id.index;
                const float share = sycl::exp(logits[std::size_t(row) * vocab + sycl::min(i, vocab - 1)] - best);
                sum += i < end ? share : 0.0f;
            }
            sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
            if (lane == 0) held[wave] = sum;
            sycl::group_barrier(it.get_group());
            if (wave == 0) {
                const float part = held[lane & 7];
                const float all = sycl::reduce_over_group(sg, lane < 8 ? part : 0.0f, sycl::plus<float>());
                if (lane == 0) sums[row * chunks + chunk] = all;
            }
        });
    });
}

// ---- grid (rows) x 32, at most 64 chunks: 5 the share of every row's best score.
SHIFTER_SYCL_KERNEL(argmax_share_final) {
    const auto args = d.constants<ArgmaxGeometry>();
    const float* partial_value = d.binding<const float>(1);
    const float* sums = d.binding<const float>(4);
    float* shares = d.binding<float>(5);
    const std::uint32_t chunks = args.chunks;
    queue.parallel_for(shifter_sycl::range(d.groups, 32), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
        const auto sg = it.get_sub_group();
        const std::uint32_t row = std::uint32_t(it.get_group(2)), lane = std::uint32_t(it.get_local_id(2));
        float value[2], sum[2];
#pragma unroll
        for (std::uint32_t i = 0; i < 2; ++i) {
            const std::uint32_t at = lane + 32 * i, from = row * chunks + sycl::min(at, chunks - 1);
            const float held = partial_value[from], part = sums[from];
            value[i] = at < chunks ? held : -3.0e38f;
            sum[i] = at < chunks ? part : 0.0f;
        }
        const float top = sycl::reduce_over_group(sg, sycl::fmax(value[0], value[1]), sycl::maximum<float>());
        const float all = sycl::reduce_over_group(sg, sum[0] * sycl::exp(value[0] - top) + sum[1] * sycl::exp(value[1] - top), sycl::plus<float>());
        if (lane == 0) shares[row] = 1.0f / all;
    });
}

// access declarations (kernel.h)
static const shifter_sycl::RegisterAccess argmax_partial_access{"argmax_partial", &misc::access::argmax_partial};
static const shifter_sycl::RegisterAccess argmax_final_access{"argmax_final", &misc::access::argmax_final};
