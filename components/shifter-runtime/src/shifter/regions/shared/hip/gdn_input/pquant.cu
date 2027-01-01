#include "hip/hip_runtime.h"
#include "shifter/kernels/hip/linear/pquant/a8.cuh"
#include "shifter/kernels/hip/linear/pquant/a16_gemv.cuh"
#include "shifter/kernels/hip/linear/pquant/a16_sliced.cuh"
#include "shifter/kernels/hip/linear/pquant/a16_matrix.h"
#include "shifter/kernels/hip/linear/pquant/a16_policy.h"
#include "shifter/kernels/hip/linear/pquant/dispatch.h"
#include "shifter/kernels/hip/linear/pquant/packed_codes.cuh"
#include "shifter/kernels/hip/linear/pquant/float_rows.cuh"
#include "shifter/recipes/types/hip/native/core/weight.h"
#include "shifter/regions/shared/hip/gdn_input/pquant.h"
#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/regions/shared/hip/gdn_input/kernels/output.cuh"
#include "shifter_quant/hip/mma_schedule.cuh"
#include "shifter/kernels/hip/linear_attention/kernels/causal_conv.cuh"
#include "shifter/kernels/hip/normalization/rmsnorm/kernel/epilogue.cuh"
#include "shifter_quant/hip/packed_a8_protection.cuh"
#include "protected_mma.cuh"
#include <array>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace shifter_native::ops::detail {
namespace {
using B = __hip_bfloat16;
constexpr int kProtectedPrefillMaxTokens = 8192;
struct DecodeGdnIO {
    const B* controls;
    const float *log_a, *bias;
    float *decay, *beta;
    const B* conv;
    B *history, *q, *k, *v, *z;
    const char* state_read;
};

// Four control CTAs share the launch with QKV/Z. Each control row uses the
// same sixteen K splits and increasing-order FP32 merge as the control MMA.
template<class Activation>
__device__ void decode_control_tile(const Activation* x, DecodeGdnIO io) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int row = lane / 4, col = 2 * (lane % 4);
    const int first = blockIdx.x * 16;
    __shared__ float partial[16][16];
    const auto load = [](const B* ptr) { return *reinterpret_cast<const unsigned*>(ptr); };
    const auto load_activation = [&](int offset) {
        if constexpr (std::is_same_v<Activation, B>) {
            return load(x + offset);
        } else {
            const auto a = __floats2bfloat162_rn(x[offset], x[offset + 1]);
            return unsigned(__bfloat16_as_ushort(a.x)) | (unsigned(__bfloat16_as_ushort(a.y)) << 16);
        }
    };
    for (int split = warp; split < 16; split += 8) {
        float c[4]{};
        #pragma unroll
        for (int t = 0; t < 128; t += 16) {
            const int offset = split * 128 + t + col;
            const B* w = io.controls + (first + row) * 2048 + offset;
            common::mma_bf16(c[0],c[1],c[2],c[3],load(w),load(w + 8 * 2048),
                load(w + 8),load(w + 8 * 2048 + 8),load_activation(offset),load_activation(offset + 8));
        }
        if (!col) {
            partial[split][row] = c[0];
            partial[split][row + 8] = c[2];
        }
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        const int h = (first + threadIdx.x) % 32;
        float sum = 0.f;
        #pragma unroll
        for (int s = 0; s < 16; ++s) sum += partial[s][threadIdx.x];
        if (first < 32) io.decay[h] = -expf(io.log_a[h]) * common::softplus(sum + io.bias[h]);
        else io.beta[h] = common::sigmoid(sum);
    }
}

template<int Columns>
__device__ void finish_decode_input(int row, const B (&values)[Columns], const DecodeGdnIO& io) {
    constexpr int channels = 8192;
    if (row >= channels) {
        #pragma unroll
        for (int c = 0; c < Columns; ++c) io.z[c * 4096 + row - channels] = values[c];
        return;
    }
    B x0=io.history[row], x1=io.history[channels+row], x2=io.history[2*channels+row];
    const B* w = io.conv + row;
    #pragma unroll
    for (int c = 0; c < Columns; ++c) {
        const B value = values[c];
        const B result = causal_conv4_silu(float(w[0]),float(w[channels]),float(w[2*channels]),
            float(w[3*channels]),float(x0),float(x1),float(x2),float(value));
        x0 = x1; x1 = x2; x2 = value;
        if (row < 2048) io.q[c * 2048 + row] = result;
        else if (row < 4096) io.k[c * 2048 + row-2048] = result;
        else io.v[c * 4096 + row-4096] = result;
    }
    io.history[row]=x0; io.history[channels+row]=x1; io.history[2*channels+row]=x2;
}
// Each warp projects kDecodeInputRows consecutive rows that share every activation load: one row
// per warp re-reads the whole activation from L1 for every 2 KiB of weights, which held the
// FP32-input packed kernel to 70% of DRAM bandwidth. Each row keeps its lanes' columns, FMA order
// and shuffle reduction; lane r finishes row r.
constexpr int kDecodeInputRows = 2, kDecodeInputWarps = 8;
constexpr int kDecodeInputBlocks = 4 + 12288 / (kDecodeInputRows * kDecodeInputWarps);

// Columns tokens share each weight row; the causal convolution advances token by token.
template<int Columns, bool Tiled = false>
__global__ void gdn_decode_input_kernel(PquantOperands p, DecodeGdnIO io) {

    if (blockIdx.x < 4) {
        #pragma unroll
        for (int c = 0; c < Columns; ++c) {
            if (c) __syncthreads();
            DecodeGdnIO column = io;
            column.decay += c * 32;
            column.beta += c * 32;
            decode_control_tile(p.x + c * 2048, column);
        }
        return;
    }
    constexpr int Rows = kDecodeInputRows;
    const int top = ((blockIdx.x - 4) * kDecodeInputWarps + threadIdx.x / 32) * Rows, lane = threadIdx.x % 32;
    float acc[Rows][Columns]{};
    #pragma unroll 2
    for (int col = lane * 8; col < 2048; col += 256) {
        uint2 w[Rows];
        #pragma unroll
        for (int r = 0; r < Rows; ++r) w[r] = *reinterpret_cast<const uint2*>(p.codes + channel_code_offset<Tiled>(top + r, col, 2048));
        #pragma unroll
        for (int c = 0; c < Columns; ++c) {
            const auto x = *reinterpret_cast<const uint4*>(p.x + c * 2048 + col);
            const unsigned pairs[]{x.x,x.y,x.z,x.w};
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const auto a = common::bf16x2_bits_to_float2(pairs[j]);
                    const auto word = j < 2 ? w[r].x : w[r].y;
                    acc[r][c] = fmaf(float(static_cast<signed char>(word >> ((j%2)*16))), a.x, acc[r][c]);
                    acc[r][c] = fmaf(float(static_cast<signed char>(word >> ((j%2)*16+8))), a.y, acc[r][c]);
                }
            }
        }
    }
    float mine[Columns]{};
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        #pragma unroll
        for (int c = 0; c < Columns; ++c) {
            #pragma unroll
            for (int d = 16; d; d /= 2) acc[r][c] += __shfl_down_sync(0xffffffffu,acc[r][c],d);
            const float total = __shfl_sync(0xffffffffu, acc[r][c], 0);
            if (lane == r) mine[c] = total;
        }
    }
#if SHIFTER_HIP_CUDA_ARCH >= 900
    // Warm the 2 MiB recurrent state as the final projection tiles retire.
    constexpr int last_tiles = 128;
    if (!threadIdx.x && blockIdx.x >= gridDim.x - last_tiles) {
        const int tile = blockIdx.x - (gridDim.x - last_tiles);
        ((void)(io.state_read + tile * 16384), (void)(16384));
    }
#endif
    if (lane >= Rows) return;
    const int row = top + lane;
    const float scale = __bfloat162float(p.scales[(row/128)*(128+2048)+row%128]);
    B values[Columns];
    #pragma unroll
    for (int c = 0; c < Columns; ++c) values[c] = __float2bfloat16_rn(mine[c] * scale);
    finish_decode_input(row, values, io);
}

// The same step for one token on SQ9 rows, whose codes take the floating-point MMA.
__global__ void gdn_decode_sq9_input_kernel(PquantOperands p, DecodeGdnIO io) {
    if (blockIdx.x < 4) {
        decode_control_tile(p.x, io);
        return;
    }
    const int top = ((blockIdx.x - 4) * kDecodeInputWarps + threadIdx.x / 32) * 2, lane = threadIdx.x % 32;
    float_rows::RowPair<PackedRowEncoding::SQ9, 2048> rows;
    rows.load(p.codes, top);
    const float2 sums = rows.dot(p.x);
#if SHIFTER_HIP_CUDA_ARCH >= 900
    constexpr int last_tiles = 128;
    if (!threadIdx.x && blockIdx.x >= gridDim.x - last_tiles) {
        const int tile = blockIdx.x - (gridDim.x - last_tiles);
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(io.state_read + tile * 16384), "r"(16384));
    }
#endif
    if (lane >= 2) return;
    const int row = top + lane;
    const float scale = __bfloat162float(p.scales[(row/128)*(128+2048)+row%128]);
    const B values[1]{__float2bfloat16_rn((lane ? sums.y : sums.x) * scale)};
    finish_decode_input(row, values, io);
}

template<PackedRowEncoding Encoding>
__global__ void gdn_decode_packed_input_kernel(PackedRows qkv, PackedRows z, const float* transformed,
                                               DecodeGdnIO io) {
    if (blockIdx.x < 4) {
        decode_control_tile(transformed, io);
        return;
    }
    constexpr int width = 2048, channels = 8192, Rows = kDecodeInputRows;
    static_assert(channels % Rows == 0, "a warp's rows stay in one bank");
    const int lane = threadIdx.x % 32;
    const int top = ((blockIdx.x - 4) * kDecodeInputWarps + threadIdx.x / 32) * Rows;
    const auto bank = top < channels ? qkv : z;
    const int local = top < channels ? top : top - channels;
    // Lane columns lane * 8 + 256 i, as packed_octet_words decodes them.
    const packed::PackedOctetCursor<Encoding> cursor[Rows]{
        {bank, local, lane * 8, width, 256}, {bank, local + 1, lane * 8, width, 256}};
    static_assert(Rows == 2);
    // Match the standalone packed vector dot's even and odd FP32 accumulators.
    float2 sum[Rows]{};
    #pragma unroll 2
    for (int i = 0; i < width / 256; ++i) {
        const auto* input = reinterpret_cast<const float2*>(transformed + lane * 8 + 256 * i);
        float2 x[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) x[k] = input[k];
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const auto weights = cursor[r][i];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const unsigned word = k < 2 ? weights.x : weights.y;
                const int shift = (k % 2) * 16;
                const float w0 = float(static_cast<signed char>(word >> shift));
                const float w1 = float(static_cast<signed char>(word >> (shift + 8)));
#if SHIFTER_HIP_CUDA_ARCH >= 1000
                sum[r] = __ffma2_rn(make_float2(w0, w1), x[k], sum[r]);
#else
                sum[r].x = fmaf(w0, x[k].x, sum[r].x);
                sum[r].y = fmaf(w1, x[k].y, sum[r].y);
#endif
            }
        }
    }
    float mine = 0.f;
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        float result = sum[r].x + sum[r].y;
        #pragma unroll
        for (int d = 16; d; d /= 2) result += __shfl_down_sync(0xffffffffu, result, d);
        const float total = __shfl_sync(0xffffffffu, result, 0);
        if (lane == r) mine = total;
    }
    if (lane < Rows) {
        const auto scale = __bfloat162float(static_cast<const B*>(bank.scales)[local + lane]);
        const B values[1]{__float2bfloat16_rn(mine * scale)};
        finish_decode_input(top + lane, values, io);
    }
}
} // namespace

namespace {
template<rmsnorm::Epilogue Gate>
__global__ void gdn_norm_rotate(const __hip_bfloat162* y, const __hip_bfloat162* gain,
                                const __hip_bfloat162* z, const __hip_bfloat162* signs,
                                float eps, __hip_bfloat162* out, const unsigned char* output_weights) {
    y += blockIdx.y * 2048; z += blockIdx.y * 2048; out += blockIdx.y * 2048;
#if SHIFTER_HIP_CUDA_ARCH >= 900
    if (!threadIdx.x && !blockIdx.y) {
        constexpr int bytes = 256 * 1024;
        ((void)(output_weights + blockIdx.x * bytes), (void)(bytes));
    }
#endif
    if (!threadIdx.x) pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int pair = blockIdx.x * 256 + warp * 64 + lane;
    const float2 a = __bfloat1622float2(y[pair]), b = __bfloat1622float2(y[pair + 32]);
    float sum = a.x*a.x + a.y*a.y + b.x*b.x + b.y*b.y;
    sum = common::warp_reduce_sum(sum);
    float inv = lane == 0 ? rsqrtf(sum * (1.f/128.f) + eps) : 0.f;
    inv = __shfl_sync(0xffffffffu, inv, 0);
    float2 h[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float2 x = i ? b : a, w = __bfloat1622float2(gain[lane + i*32]);
        const float2 g = __bfloat1622float2(z[pair + i*32]), s = __bfloat1622float2(signs[pair + i*32]);
        const float lo = float(__float2bfloat16_rn(rmsnorm::apply_epilogue<Gate>(x.x,inv,w.x,g.x))) * s.x;
        const float hi = float(__float2bfloat16_rn(rmsnorm::apply_epilogue<Gate>(x.y,inv,w.y,g.y))) * s.y;
        h[i] = {lo + hi, lo - hi};
        #pragma unroll
        for (int stride = 1; stride < 32; stride *= 2) {
            const float2 other = {__shfl_xor_sync(0xffffffffu,h[i].x,stride),
                                  __shfl_xor_sync(0xffffffffu,h[i].y,stride)};
            h[i] = (lane & stride) ? make_float2(other.x-h[i].x,other.y-h[i].y)
                                   : make_float2(h[i].x+other.x,h[i].y+other.y);
        }
    }
    const float2 lo=h[0], hi=h[1];
    h[0]={lo.x+hi.x,lo.y+hi.y}; h[1]={lo.x-hi.x,lo.y-hi.y};
    __shared__ float2 exchange[2][128];
    // All four head partials are available after one block barrier. Preserve
    // the H128 and H256 butterfly order while reading each partial directly.
    exchange[0][threadIdx.x] = h[0];
    exchange[1][threadIdx.x] = h[1];
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const auto a = exchange[i][lane], b = exchange[i][lane + 32];
        const auto c = exchange[i][lane + 64], d = exchange[i][lane + 96];
        const float2 low = (warp & 1) ? make_float2(a.x-b.x,a.y-b.y) : make_float2(a.x+b.x,a.y+b.y);
        const float2 high = (warp & 1) ? make_float2(c.x-d.x,c.y-d.y) : make_float2(c.x+d.x,c.y+d.y);
        h[i] = (warp & 2) ? make_float2(low.x-high.x,low.y-high.y) : make_float2(low.x+high.x,low.y+high.y);
    }
    #pragma unroll
    for (int i=0;i<2;++i)
        out[pair+i*32]=__floats2bfloat162_rn(h[i].x*0.04419417382415922f,h[i].y*0.04419417382415922f);
}
}
namespace {
template<bool Dependent, int Columns = 1, bool Tiled = false>
__global__ void gdn_decode_output_kernel(PquantOperands p, B* output) {
    const int lane = threadIdx.x % 32, row = blockIdx.x * 4 + threadIdx.x / 32;
    const auto* w = p.codes + channel_code_offset<Tiled>(row, lane * 8, 4096);
    constexpr int step = Tiled ? 256 * 16 : 256;
    const uint2 first = *reinterpret_cast<const uint2*>(w);
    if constexpr (Dependent) pdl::wait_for_dependencies();
    float sum[Columns]{};
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint2 weight = i ? *reinterpret_cast<const uint2*>(w + i*step) : first;
        #pragma unroll
        for (int c = 0; c < Columns; ++c) {
            const uint4 in = *reinterpret_cast<const uint4*>(p.x + c*4096 + lane*8 + i*256);
            const unsigned pairs[4] = {in.x,in.y,in.z,in.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 v = common::bf16x2_bits_to_float2(pairs[j]);
                const unsigned word = j < 2 ? weight.x : weight.y;
                sum[c] = fmaf(float(static_cast<signed char>(word >> ((j%2)*16))),v.x,sum[c]);
                sum[c] = fmaf(float(static_cast<signed char>(word >> ((j%2)*16+8))),v.y,sum[c]);
            }
        }
    }
    const float scale = float(p.scales[(row/128)*(4096+128)+row%128]);
    #pragma unroll
    for (int c = 0; c < Columns; ++c) {
        #pragma unroll
        for (int d=16; d; d/=2) sum[c] += __shfl_down_sync(0xffffffffu,sum[c],d);
        if (!lane) output[c * 2048 + row] = __float2bfloat16_rn(sum[c] * scale);
    }
}
}
namespace {
// One token on SQ9 or BF16 rows: two rows a warp, two warps a block.
template<bool Dependent, PackedRowEncoding E>
__global__ void gdn_decode_float_output_kernel(PquantOperands p, B* output) {
    const int lane = threadIdx.x % 32, top = (blockIdx.x * 2 + threadIdx.x / 32) * 2;
    float_rows::RowPair<E, 4096> rows;
    rows.load(p.codes, top);
    if constexpr (Dependent) pdl::wait_for_dependencies();
    const float2 sums = rows.dot(p.x);
    if (lane >= 2) return;
    const int row = top + lane;
    output[row] = __float2bfloat16_rn((lane ? sums.y : sums.x) * float_rows::scale(p.scales, (row/128)*(4096+128)+row%128));
}
}
void gdn_decode_output_4096(const Tensor& rotated, const Weight& w, Tensor& out, CudaExecutionView execution) {
    auto stream = execution.stream();
    const bool dependent = pdl::supported(execution.capabilities().capability);
    const auto p = pquant_operands(rotated, w);
    auto* dst = static_cast<B*>(out.data);
    if (w.qtype != QType::PQ_INT8_CHANNEL_BF16) {
        if (rotated.ne[1] != 1) throw std::invalid_argument("the SQ9 and BF16 GDN output projects one token");
        const auto launch = [&]<PackedRowEncoding E>() {
            if (dependent) CUDA_CHECK(pdl::launch_dependent({512,64,0,stream},gdn_decode_float_output_kernel<true,E>,p,dst));
            else gdn_decode_float_output_kernel<false,E><<<512,64,0,stream>>>(p,dst);
        };
        if (w.qtype == QType::BF16_ROWS) launch.template operator()<PackedRowEncoding::BF16>();
        else launch.template operator()<PackedRowEncoding::SQ9>();
    } else {
        const auto launch = [&]<int Columns, bool Tiled>() {
            if (dependent) CUDA_CHECK(pdl::launch_dependent({512,128,0,stream},gdn_decode_output_kernel<true,Columns,Tiled>,p,dst));
            else gdn_decode_output_kernel<false,Columns,Tiled><<<512,128,0,stream>>>(p,dst);
        };
        if (rotated.ne[1] == 2) p.tiled ? launch.template operator()<2,true>() : launch.template operator()<2,false>();
        else p.tiled ? launch.template operator()<1,true>() : launch.template operator()<1,false>();
    }
    CUDA_CHECK(hipGetLastError());
}

namespace {
// Each block produces a complete token, so protection sees the same 4096 values
// and uses the same reduction and sorted outlier list as standalone preparation.
template<rmsnorm::Epilogue Gate>
__global__ void gated_protected_a8(PquantOperands p, PquantA8Workspace a,
                                   const B* gain, const B* gate, const B* signs, float eps) {
    constexpr int width = 4096;
    __shared__ B values[width];
    const int token = blockIdx.x;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    using Pair = __hip_bfloat162;
    constexpr int pairs_per_group = 256;
    const int group = warp * pairs_per_group;
    const int token_base = token * width / 2 + group;
    float2 butterfly[8];
    #pragma unroll
    for (int head = 0; head < 4; ++head) {
        const int pair = head * 64 + lane;
        const float2 a = __bfloat1622float2(reinterpret_cast<const Pair*>(p.x)[token_base+pair]);
        const float2 b = __bfloat1622float2(reinterpret_cast<const Pair*>(p.x)[token_base+pair+32]);
        float sum = common::warp_reduce_sum(a.x*a.x + a.y*a.y + b.x*b.x + b.y*b.y);
        float inv = lane == 0 ? rsqrtf(sum * (1.f/128.f) + eps) : 0.f;
        inv = __shfl_sync(0xffffffffu,inv,0);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int offset = pair + i*32;
            const auto x = i ? b : a;
            const auto w = __bfloat1622float2(reinterpret_cast<const Pair*>(gain)[lane+i*32]);
            const auto z = __bfloat1622float2(reinterpret_cast<const Pair*>(gate)[token_base+offset]);
            const auto sign = __bfloat1622float2(reinterpret_cast<const Pair*>(signs)[group+offset]);
            const float lo = float(__float2bfloat16_rn(rmsnorm::apply_epilogue<Gate>(x.x,inv,w.x,z.x))) * sign.x;
            const float hi = float(__float2bfloat16_rn(rmsnorm::apply_epilogue<Gate>(x.y,inv,w.y,z.y))) * sign.y;
            float2 h = {lo+hi,lo-hi};
            #pragma unroll
            for (int stride=1; stride<32; stride*=2) {
                const float2 other = {__shfl_xor_sync(0xffffffffu,h.x,stride),
                                      __shfl_xor_sync(0xffffffffu,h.y,stride)};
                h = (lane & stride) ? make_float2(other.x-h.x,other.y-h.y)
                                    : make_float2(h.x+other.x,h.y+other.y);
            }
            butterfly[head*2+i] = h;
        }
    }
    #pragma unroll
    for (int stride=1; stride<8; stride*=2) {
        #pragma unroll
        for (int i=0; i<8; ++i) if (!(i&stride)) {
            const auto a=butterfly[i], b=butterfly[i+stride];
            butterfly[i]=make_float2(a.x+b.x,a.y+b.y);
            butterfly[i+stride]=make_float2(a.x-b.x,a.y-b.y);
        }
    }
    #pragma unroll
    for (int i=0; i<8; ++i) {
        constexpr float norm=0.04419417382415922f;
        reinterpret_cast<Pair*>(values)[group+i*32+lane] =
            __floats2bfloat162_rn(butterfly[i].x*norm,butterfly[i].y*norm);
    }
    __syncthreads();
    quantize_a8_outliers_body<width>(p,a,PquantDomains{},nullptr,nullptr,token,0,values);
}
} // namespace

bool try_protected_prefill_linear(const Tensor& input, const Weight& weight, Tensor& out,
                                  MemoryArena& work, hipStream_t stream, bool compact_shared_down) {
    const auto tokens = input.ne[1];
#if SHIFTER_NATIVE_HAS_TMA
    constexpr bool narrow = false;
#else
    constexpr bool narrow = true;   // the staged kernel also serves K = 512 (the shared expert's down projection)
#endif
    if (tokens < 512 || tokens > kProtectedPrefillMaxTokens || !weight.shared_pquant_input_scales ||
        !weight.rotation_signs || weight.pre_rotation_scales || weight.a4_offsets ||
        weight.qtype != QType::PQ_INT8_CHANNEL_BF16 || weight.layout != QuantLayout::PquantChannelM128 || weight.n % 128 ||
        (weight.k != 2048 && weight.k != 4096 && !(narrow && weight.k == 512))) return false;
    auto scope = work.scope();
    auto a = allocate_pquant_a8(work, weight.n, weight.k, tokens, true, 1);
    a.shared_input_scales = true;
    quantize_pquant_a8(input, weight, nullptr, a, stream);
    const auto p = pquant_operands(input, weight);
    const LinearBf16Output dest{static_cast<B*>(out.data), weight.n};
    if (weight.k == 2048)
        launch_gdn_mma<A8TmaMmaSchedule<64,128,128,2,4,3,1>,2048>(p,a,dest,stream);
    else if (weight.k == 4096)
        launch_gdn_mma<A8TmaMmaSchedule<128,128,128,4,2,2,1>,4096>(p,a,dest,stream);
#if !SHIFTER_NATIVE_HAS_TMA
    else if (compact_shared_down && tokens >= 1024 && a.outliers.counts) {
        // Smaller row tiles let the shared expert run beside the routed GEMM on short prompts.
        using Shape = ProtectedIgemmSharedDownShape;
        const int blocks = (p.rows / Shape::kRows) * ((p.tokens + Shape::kTokens - 1) / Shape::kTokens);
        protected_gdn_igemm<512, Shape><<<blocks, Shape::kThreads, 0, stream>>>(p, a, dest, 8);
        CUDA_CHECK(hipGetLastError());
    } else
        launch_gdn_mma<A8TmaMmaSchedule<64,128,128,2,4,3,1>,512>(p,a,dest,stream);
#endif
    return true;
}

bool try_shared_prefill_swiglu(const Tensor& input, const Weight& w, Tensor& out,
                               MemoryArena& work, hipStream_t stream) {
    using Shape = ProtectedIgemmShape;
    using Output = ProtectedIgemmSwigluOutput;
    const int tokens = input.ne[1];
    if (tokens < 512 || tokens > kProtectedPrefillMaxTokens || w.k != 2048 ||
        w.n != 2 * Output::width || out.ne[0] != Output::width ||
        !w.shared_pquant_input_scales || !w.rotation_signs || w.pre_rotation_scales ||
        w.a4_offsets || w.qtype != QType::PQ_INT8_CHANNEL_BF16 || w.layout != QuantLayout::PquantChannelM128) return false;

    auto scope = work.scope();
    auto activation = allocate_pquant_a8(work, w.n, w.k, tokens, true, 1);
    activation.shared_input_scales = true;
    quantize_pquant_a8(input, w, nullptr, activation, stream);
    const int blocks = (w.n / Shape::kRows) * ((tokens + Shape::kTokens - 1) / Shape::kTokens);
    protected_gdn_igemm<2048><<<blocks, Shape::kThreads, 0, stream>>>(
        pquant_operands(input, w), activation, Output{static_cast<B*>(out.data)}, 8);
    CUDA_CHECK(hipGetLastError());
    return true;
}

bool try_attention_prefill_qkv(const Tensor& input, const Weight& weight,
                               std::array<Tensor, 3>& outputs, MemoryArena& work, hipStream_t stream, int first_query) {
    if (input.ne[1] < 512 || input.ne[1] > kProtectedPrefillMaxTokens || input.ne[0] != 2048 ||
        weight.k != 2048 || weight.n != 9216 || outputs[0].ne[0] != 8192 ||
        outputs[1].ne[0] != 512 || outputs[2].ne[0] != 512 ||
        !weight.shared_pquant_input_scales || !weight.rotation_signs ||
        weight.pre_rotation_scales || weight.a4_offsets || weight.qtype != QType::PQ_INT8_CHANNEL_BF16 ||
        weight.layout != QuantLayout::PquantChannelM128)
        return false;

    auto scope = work.scope();
    auto a = allocate_pquant_a8(work, weight.n, weight.k, input.ne[1], true, 1);
    a.shared_input_scales = true;
    quantize_pquant_a8(input, weight, nullptr, a, stream);
    LinearBf16SegmentedOutput<8192,512,512> dest{{static_cast<B*>(outputs[0].data),
        static_cast<B*>(outputs[1].data), static_cast<B*>(outputs[2].data)}};
#if !SHIFTER_NATIVE_HAS_TMA
    if (first_query > 0) {
        using Shape = ProtectedIgemmShape;
        constexpr int query_width = 8192, kv_width = 1024, group_rows = 16;
        const int tokens = input.ne[1], tiles = (tokens + Shape::kTokens - 1) / Shape::kTokens;
        const int skipped = first_query == tokens ? tiles : first_query / Shape::kTokens;
        const int blocks = ((tiles - skipped) * query_width + tiles * kv_width) / Shape::kRows;
        protected_gdn_igemm<2048, Shape, decltype(dest), true><<<blocks, Shape::kThreads, 0, stream>>>(
            pquant_operands(input, weight), a, dest, group_rows, skipped);
        CUDA_CHECK(hipGetLastError());
        return true;
    }
#endif
    launch_gdn_mma<A8TmaMmaSchedule<128,128,128,2,4,2,1>,2048>(
        pquant_operands(input, weight), a, dest, stream);
    return true;
}

bool try_gdn_prefill_input(const Tensor& x,const Weight& w,Tensor& qkv,Tensor& z,MemoryArena& work,hipStream_t stream) {
    if (x.ne[1] >= 512 && x.ne[1] <= kProtectedPrefillMaxTokens && w.k == 2048 && w.n == 12288 &&
        qkv.ne[0] == 8192 && z.ne[0] == 4096 && w.shared_pquant_input_scales &&
        w.rotation_signs && !w.pre_rotation_scales && !w.a4_offsets &&
        w.qtype == QType::PQ_INT8_CHANNEL_BF16) {
        auto scope=work.scope();
        auto a=allocate_pquant_a8(work,w.n,w.k,x.ne[1],true,1);
        a.shared_input_scales=true;
        quantize_pquant_a8(x,w,nullptr,a,stream);
        LinearBf16SegmentedOutput<8192,4096> output{{static_cast<B*>(qkv.data),static_cast<B*>(z.data)}};
        const auto p=pquant_operands(x,w);
        if(p.tiled)launch_tiled_products<2048>(p,a,output,stream);
        else launch_gdn_mma<A8TmaMmaSchedule<128,128,128,2,4,2,1>,2048>(p,a,output,stream);
        return true;
    }
    return false;
}

bool try_gdn_prefill_output(const Tensor& y, const Tensor& gain, const Tensor& z, const Weight& w,
                            float eps, bool sigmoid, Tensor& out, MemoryArena& workspace, hipStream_t stream) {
    if (y.ne[0] != 128 || y.ne[1] != 32 || y.ne[2] < 32 || w.k != 4096 || w.n != 2048 ||
        w.qtype != QType::PQ_INT8_CHANNEL_BF16 || !w.rotation_signs || w.pre_rotation_scales ||
        !w.shared_pquant_input_scales || w.a4_offsets) return false;
    auto scope = workspace.scope();
    const auto p = pquant_operands(y.view({w.k,y.ne[2]}),w);
    auto a = allocate_pquant_a8(workspace,w.n,w.k,p.tokens,true);
    a.shared_input_scales = true;
    const auto prepare = [&]<rmsnorm::Epilogue Gate>() {
        gated_protected_a8<Gate><<<p.tokens,256,sizeof(OutlierShared<4096,false>),stream>>>(
            p,a,static_cast<const B*>(gain.data),static_cast<const B*>(z.data),
            static_cast<const B*>(w.rotation_signs),eps);
    };
    if (sigmoid) prepare.template operator()<rmsnorm::Epilogue::SigmoidGated>();
    else prepare.template operator()<rmsnorm::Epilogue::SiluGated>();
    CUDA_CHECK(hipGetLastError());
    if(p.tiled){
        launch_tiled_products<4096>(p,a,LinearBf16Output{static_cast<B*>(out.data),w.n},stream);
        return true;
    }
    if(p.tokens>=512 && p.tokens<=kProtectedPrefillMaxTokens){
        LinearBf16Output dest{static_cast<B*>(out.data),w.n};
        if(p.tokens<=640)
            launch_gdn_mma<A8TmaMmaSchedule<64,128,128,2,4,3,1>,4096>(p,a,dest,stream);
        else
            launch_gdn_mma<A8TmaMmaSchedule<128,128,128,4,2,2,1>,4096>(p,a,dest,stream);
        return true;
    }
    launch_pquant_a8<false>(p,a,LinearBf16Output{static_cast<B*>(out.data),w.n},
                            LinearIdentityEpilogue{},stream,PquantIdentityRows{});
    CUDA_CHECK(hipGetLastError());
    return true;
}

namespace {
// Up to 32 BF16 columns against tiled codes: the window kernel that plain rows take in consistent execution.
template<int K,class Output>
void launch_tiled_window(const Tensor& rotated,const Weight& w,Output out,hipStream_t stream) {
    if (!channel_window_mma_supported(w,rotated.ne[1]) || w.k != K)
        throw std::invalid_argument("tiled INT8 rows take windows of at most 32 columns");
    const auto p = pquant_operands(rotated,w);
    constexpr int columns = kChannelWindowColumns<K>;
    CUDA_CHECK(pdl::launch_overlapped({dim3((p.tokens+columns-1)/columns,p.rows/16),dim3(K/8),0,stream},
        channel_bf16_window<K,Output,LinearIdentityEpilogue,PquantTiledRows>,p,out,LinearIdentityEpilogue{},PquantTiledRows{}));
}
// The input as the kernels behind the rotation take it, in `work`.
Tensor rotated_input(const Tensor& x,Weight& w,MemoryArena& work,hipStream_t stream) {
    if (!w.rotation_signs) return x;
    auto rotated = work.alloc(DType::BF16,{w.k,x.ne[1]},256);
    rotate_pquant_bf16_input(x,w,rotated,stream);
    w.rotation_signs = nullptr;
    return rotated;
}
}

void gdn_tiled_input(const Tensor& x,Weight w,const std::array<Tensor,2>& outputs,MemoryArena& work,hipStream_t stream,bool allow_a8,
                     bool short_a8) {
    const int tokens = x.ne[1];
    if (w.layout != QuantLayout::PquantChannelM128Tiles || w.n != 12288 || w.k != 2048 ||
        outputs[0].ne[0] != 8192 || outputs[1].ne[0] != 4096) throw std::invalid_argument("not a tiled linear attention input projection");
    auto scope = work.scope();
    const LinearBf16SegmentedOutput<8192,4096> out{{static_cast<B*>(outputs[0].data),static_cast<B*>(outputs[1].data)}};
    if (tokens <= 32) {
        const auto input = rotated_input(x,w,work,stream);
        return launch_tiled_window<2048>(input,w,out,stream);
    }
    if (!allow_a8 || (!short_a8 && pquant_prefer_mid_a16(w.n,w.k,tokens))) return pquant_a16_split(x,w,outputs,work,stream);
    // As for plain rows, short prompts are rotated by a kernel of their own.
    const auto input = tokens < 128 ? rotated_input(x,w,work,stream) : x;
    auto a = allocate_pquant_a8(work,w.n,w.k,tokens,true,1);
    a.shared_input_scales = w.shared_pquant_input_scales;
    quantize_pquant_a8(input,w,nullptr,a,stream);
    launch_tiled_products<2048>(pquant_operands(input,w),a,out,stream);
}

void gdn_tiled_output(const Tensor& x,Weight w,Tensor& out,MemoryArena& work,hipStream_t stream) {
    if (w.layout != QuantLayout::PquantChannelM128Tiles) throw std::invalid_argument("not a tiled linear attention output projection");
    auto scope = work.scope();
    const auto input = rotated_input(x,w,work,stream);
    launch_tiled_window<4096>(input,w,LinearBf16Output{static_cast<B*>(out.data),w.n},stream);
}

void gdn_decode_norm_rotate(const Tensor& y, const Tensor& gain, const Tensor& z, const void* signs,
                            float eps, bool sigmoid, Tensor& rotated, const void* output_weights, hipStream_t stream) {
    const auto launch = [&]<rmsnorm::Epilogue Kind>() {
        CUDA_CHECK(pdl::launch_dependent({dim3(8, y.ne[2]), dim3(128), 0, stream}, gdn_norm_rotate<Kind>,
            static_cast<const __hip_bfloat162*>(y.data),
            static_cast<const __hip_bfloat162*>(gain.data), static_cast<const __hip_bfloat162*>(z.data),
            static_cast<const __hip_bfloat162*>(signs), eps, static_cast<__hip_bfloat162*>(rotated.data),
            static_cast<const unsigned char*>(output_weights)));
    };
    if (sigmoid) launch.template operator()<rmsnorm::Epilogue::SigmoidGated>();
    else launch.template operator()<rmsnorm::Epilogue::SiluGated>();
    CUDA_CHECK(hipGetLastError());
}

void gdn_decode_input_2048(const Tensor& rotated, const Weight& weights, const void* controls,
                           const Tensor& log_a, const Tensor& bias, Tensor& decay, Tensor& beta,
                           const Tensor& conv, Tensor& history, const void* recurrent_state, Tensor& q, Tensor& k, Tensor& v,
                           Tensor& z, hipStream_t stream) {
    using B = __hip_bfloat16;
    DecodeGdnIO io{static_cast<const B*>(controls), static_cast<const float*>(log_a.data),
        static_cast<const float*>(bias.data), static_cast<float*>(decay.data), static_cast<float*>(beta.data),
        static_cast<const B*>(conv.data), static_cast<B*>(history.data), static_cast<B*>(q.data),
        static_cast<B*>(k.data), static_cast<B*>(v.data), static_cast<B*>(z.data),
        static_cast<const char*>(recurrent_state)};
    constexpr int threads = 32 * kDecodeInputWarps;
    if (weights.qtype == QType::PQ_INT9_CHANNEL_BF16) {
        if (rotated.ne[1] != 1) throw std::invalid_argument("the SQ9 GDN input projects one token");
        gdn_decode_sq9_input_kernel<<<kDecodeInputBlocks,threads,0,stream>>>(pquant_operands(rotated,weights), io);
    }
    else {
        const auto p = pquant_operands(rotated, weights);
        const auto launch = [&]<bool Tiled>() {
            if (rotated.ne[1] == 2) gdn_decode_input_kernel<2,Tiled><<<kDecodeInputBlocks,threads,0,stream>>>(p, io);
            else gdn_decode_input_kernel<1,Tiled><<<kDecodeInputBlocks,threads,0,stream>>>(p, io);
        };
        if (p.tiled) launch.template operator()<true>();
        else launch.template operator()<false>();
    }
    CUDA_CHECK(hipGetLastError());
}

void gdn_decode_packed_input_2048(PackedRows qkv, PackedRows z, PackedRowEncoding encoding,
                                  const float* transformed, const void* controls,
                                  const Tensor& log_a, const Tensor& bias, Tensor& decay, Tensor& beta,
                                  const Tensor& conv, Tensor& history, Tensor& q, Tensor& k, Tensor& v,
                                  Tensor& z_out, hipStream_t stream) {
    DecodeGdnIO io{static_cast<const B*>(controls), static_cast<const float*>(log_a.data),
        static_cast<const float*>(bias.data), static_cast<float*>(decay.data), static_cast<float*>(beta.data),
        static_cast<const B*>(conv.data), static_cast<B*>(history.data), static_cast<B*>(q.data),
        static_cast<B*>(k.data), static_cast<B*>(v.data), static_cast<B*>(z_out.data), nullptr};
    const auto launch = [&]<PackedRowEncoding Encoding>() {
        gdn_decode_packed_input_kernel<Encoding><<<kDecodeInputBlocks, 32 * kDecodeInputWarps, 0, stream>>>(
            qkv, z, transformed, io);
    };
    switch (encoding) {
    case PackedRowEncoding::SQ4: launch.template operator()<PackedRowEncoding::SQ4>(); break;
    case PackedRowEncoding::SQ5: launch.template operator()<PackedRowEncoding::SQ5>(); break;
    case PackedRowEncoding::SQ6: launch.template operator()<PackedRowEncoding::SQ6>(); break;
    default: throw std::invalid_argument("unsupported packed GDN input codec");
    }
    CUDA_CHECK(hipGetLastError());
}

void pquant_gdn_projection(const Tensor& x,const Weight& w,Tensor& qkv,Tensor& z,hipStream_t stream,PquantA8Workspace scratch) {
    validate_pquant_weight(w);
    scratch.shared_input_scales = w.shared_pquant_input_scales;
    if(w.k==2048 && w.n==12288) {
        LinearBf16SegmentedOutput<8192,4096> out{{static_cast<__hip_bfloat16*>(qkv.data),static_cast<__hip_bfloat16*>(z.data)}};
        if(channel_bf16_gemv_supported(w,x.ne[1])) {
            launch_channel_bf16_gemv(pquant_operands(x,w),out,LinearIdentityEpilogue{},stream,{},false,channel_window_mma_supported(w,x.ne[1]));
            CUDA_CHECK(hipGetLastError());return;
        }
        if(scratch.codes && scratch.scales) {
            quantize_pquant_a8(x,w,nullptr,scratch,stream);
            launch_pquant_a8<false>(pquant_operands(x,w),scratch,out,LinearIdentityEpilogue{},stream);
        } else if(scratch.codes)pquant_a16_gdn(x,w,qkv,z,scratch.codes,stream);
        else launch_pquant_a16<false,4>(pquant_operands(x,w),out,LinearIdentityEpilogue{},stream);
        return;
    }
    LinearBf16SegmentedOutput<10240,6144> out{{static_cast<__hip_bfloat16*>(qkv.data),static_cast<__hip_bfloat16*>(z.data)}};
    if(scratch.codes&&scratch.scales) {
        quantize_pquant_a8(x,w,nullptr,scratch,stream);
        launch_pquant_a8<false>(pquant_operands(x,w),scratch,out,LinearIdentityEpilogue{},stream);
    } else if(scratch.codes) {
        pquant_a16_gdn(x,w,qkv,z,scratch.codes,stream);
    } else launch_pquant_a16<false,4>(pquant_operands(x,w),out,LinearIdentityEpilogue{},stream);
}

using ConvGeometry = GdnConvGeometry<6144>;

namespace {

template<class Output>
struct GdnParentOutput {
    Output output;int begin;
    __device__ void store(int row,int token,float p)const{output.store(row+begin,token,p);}
};
template<class Output>
void launch_integer_decode(const Tensor& x,const Weight& w,Output out,void* prepared,hipStream_t stream) {
    prepare_pquant_a16_input(x,w,prepared,stream);
    using S=A16SlicedKMmaSchedule<8,8,2>;
    for(int d=0;d<2;++d) {
        const int begin=d?10240:0,rows=d?6144:10240;
        auto p=pquant_operands(x,w);p.rows=rows;
        p.x=static_cast<const __hip_bfloat16*>(prepared)+std::int64_t(d)*w.k;
        p.codes+=std::int64_t(begin)*w.k;
        p.scales+=std::int64_t(begin/128)*(128+w.k);
        using Destination=GdnParentOutput<Output>;
        pquant_a16_sliced_kernel<false,S,Destination,LinearIdentityEpilogue,PquantIdentityRows>
            <<<rows/16,S::kThreads,0,stream>>>(p,Destination{out,begin},LinearIdentityEpilogue{},PquantIdentityRows{},0);
    }
}


using SnapshotLaunch = void (*)(const Tensor&, const Weight&, const Tensor&,
                                const ConstStateFieldView&, const Tensor&,
                                const gdn_input::HistoryDestination&, Tensor&, Tensor&, Tensor&,
                                Tensor&, hipStream_t);
using RecordLaunch   = void (*)(const Tensor&, const Weight&, const Tensor&,
                              const ConstStateFieldView&, const Tensor&, Tensor&, Tensor&, Tensor&,
                              Tensor&, Tensor&, hipStream_t);

template <int ActiveTokens, class Publish>
void launch_small_t(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                    const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                    Tensor& query, Tensor& key, Tensor& value, Tensor& z, Publish publish,
                    hipStream_t stream) {
    validate_pquant_weight(weight);
    launch_pquant_a16<false,ActiveTokens>(pquant_operands(x,weight),
        make_gdn_conv_output<ConvGeometry, ActiveTokens>(conv_weight, conv_states, valid_columns,
                                                         query, key, value, z, publish),
        GdnConvRowEpilogue<ActiveTokens>{}, stream);
}

template <int ActiveTokens>
void launch_snapshot_small_t(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                             const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                             const gdn_input::HistoryDestination& destination, Tensor& query,
                             Tensor& key, Tensor& value, Tensor& z, hipStream_t stream) {
    launch_small_t<ActiveTokens>(
        x, weight, conv_weight, conv_states, valid_columns, query, key, value, z,
        make_snapshot_history_publish(destination, ConvGeometry::channels), stream);
}

template <int ActiveTokens>
void launch_record_small_t(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                           const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                           Tensor& conv_record, Tensor& query, Tensor& key, Tensor& value,
                           Tensor& z, hipStream_t stream) {
    launch_small_t<ActiveTokens>(x, weight, conv_weight, conv_states, valid_columns, query, key,
                                 value, z,
                                 RecordColumnPublish{static_cast<__hip_bfloat16*>(conv_record.data),
                                                     ConvGeometry::channels, ActiveTokens},
                                 stream);
}

void launch_snapshot_decode(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                            const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                            const gdn_input::HistoryDestination& destination, Tensor& query,
                            Tensor& key, Tensor& value, Tensor& z, hipStream_t stream,void* prepared,float* activation_scales,signed char* activation_residual) {
    if(prepared) {
        auto out=make_gdn_conv_output<ConvGeometry,1>(conv_weight,conv_states,valid_columns,query,key,value,z,
            make_snapshot_history_publish(destination,ConvGeometry::channels));
        if(activation_scales) {
            const PquantA8Workspace a{static_cast<signed char*>(prepared),activation_scales,activation_residual};
            quantize_pquant_a8(x,weight,nullptr,a,stream);
            pquant_a8_gemv_kernel<false,false,false><<<weight.n/16,256,0,stream>>>(pquant_operands(x,weight),a,pquant_domains(weight.n),out,GdnConvRowEpilogue<1>{},PquantIdentityRows{});
            CUDA_CHECK(hipGetLastError());return;
        }
        return launch_integer_decode(x,weight,out,prepared,stream);
    }

    launch_small_t<1>(x,weight,conv_weight,conv_states,valid_columns,query,key,value,z,
        make_snapshot_history_publish(destination,ConvGeometry::channels),stream);
}

template <std::size_t... Offsets>
constexpr auto make_snapshot_launchers(std::index_sequence<Offsets...>) {
    return std::array<SnapshotLaunch, sizeof...(Offsets)>{
        &launch_snapshot_small_t<2 + static_cast<int>(Offsets)>...};
}

template <std::size_t... Offsets>
constexpr auto make_record_launchers(std::index_sequence<Offsets...>) {
    return std::array<RecordLaunch, sizeof...(Offsets)>{
        &launch_record_small_t<2 + static_cast<int>(Offsets)>...};
}

constexpr auto kSnapshotLaunchers = make_snapshot_launchers(std::make_index_sequence<3 - 2 + 1>{});
constexpr auto kRecordLaunchers   = make_record_launchers(std::make_index_sequence<3 - 2 + 1>{});

} // namespace

void launch_pquant_gdn_snapshot_fused(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                                   const ConstStateFieldView& conv_states,
                                   const Tensor& valid_columns,
                                   const gdn_input::HistoryDestination& destination, Tensor& query,
                                   Tensor& key, Tensor& value, Tensor& z, hipStream_t stream,void* prepared,float* activation_scales,signed char* activation_residual) {
    if (x.ne[2] != 1 || x.ne[1] <= 0 || x.ne[1] > 3) {
        throw std::invalid_argument("pquant GDN snapshot fused: unsupported B/W");
    }
    if (x.ne[1] == 1) {
        launch_snapshot_decode(x, weight, conv_weight, conv_states, valid_columns, destination,
                               query, key, value, z, stream, prepared, activation_scales, activation_residual);
        return;
    }
    kSnapshotLaunchers[static_cast<std::size_t>(x.ne[1] - 2)](x, weight, conv_weight, conv_states,
                                                              valid_columns, destination, query,
                                                              key, value, z, stream);
}

void launch_pquant_gdn_record_fused(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                                 const ConstStateFieldView& conv_states,
                                 const Tensor& valid_columns, Tensor& conv_record, Tensor& query,
                                 Tensor& key, Tensor& value, Tensor& z, hipStream_t stream) {
    if (x.ne[2] != 1 || x.ne[1] < 2 || x.ne[1] > 3) {
        throw std::invalid_argument("pquant GDN record fused: unsupported B/W");
    }
    kRecordLaunchers[static_cast<std::size_t>(x.ne[1] - 2)](x, weight, conv_weight, conv_states,
                                                            valid_columns, conv_record, query, key,
                                                            value, z, stream);
}

} // namespace shifter_native::ops::detail
