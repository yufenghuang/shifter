// Adapted from Basalt (MIT); see kernels.h.
#include "shifter/regions/shared/cuda/vision/kernels.h"

#include "shifter/kernels/cuda/linear/pquant/fused_a8.cuh"
#include "shifter/regions/shared/cuda/vision/attention.cuh"
#include "shifter/regions/shared/cuda/vision/attention_int8.cuh"

namespace shifter_native::vision {
namespace {

__device__ __forceinline__ float gelu_tanh(float x) {
    // (1 + tanh u) / 2 = 1 / (1 + 2^(-2 u log2 e)), without the branches of tanhf
    float inverse;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inverse) : "f"(1.0f + power_of_two(-2.302208198144325f * x * (1.0f + 0.044715f * x * x))));
    return x * inverse;
}
__device__ __forceinline__ float gelu_erf(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f)); }

__global__ void patches_k(const std::uint8_t* pixels, float* out, std::size_t count) {
    const std::size_t i = (std::size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = (float) pixels[i] / 127.5f - 1.0f;
}

// Row in merge order -> patch row and column.
__device__ __forceinline__ void patch_of(int t, int gx, int& py, int& px) {
    const int cell = t >> 2, r = t & 3, per = gx >> 1;
    py = (cell / per) * 2 + (r >> 1);
    px = (cell % per) * 2 + (r & 1);
}

// Bilinear taps along one axis of a table of `side` entries, corners aligned.
__device__ __forceinline__ void taps(int side, int size, int i, int& i0, int& i1, float& d) {
    const float at = size > 1 ? (float) i * (float) (side - 1) / (float) (size - 1) : 0.0f;
    i0 = min((int) floorf(at), side - 1);
    i1 = min(i0 + 1, side - 1);
    d = at - (float) i0;
}

__device__ __forceinline__ float read(const float* x) { return *x; }
__device__ __forceinline__ float read(const __half* x) { return __half2float(*x); }
__device__ __forceinline__ void write(float* x, float v) { *x = v; }
__device__ __forceinline__ void write(__half* x, float v) { *x = __float2half_rn(v); }
// launch(the rows in their type)
template <class F>
void with_rows(const Residual& x, F&& launch) {
    if (x.half) launch(static_cast<__half*>(x.rows)); else launch(static_cast<float*>(x.rows));
}

template <class T>
__global__ void embed_k(const float* patches, T* x, const float* bias, const float* table, int side, int width, int gx, int gy) {
    const int t = blockIdx.x;
    int py, px, x0, x1, y0, y1;
    float dx, dy;
    patch_of(t, gx, py, px);
    taps(side, gx, px, x0, x1, dx);
    taps(side, gy, py, y0, y1, dy);
    const float *a = table + (std::size_t) (y0 * side + x0) * width, *b = table + (std::size_t) (y0 * side + x1) * width,
                *c = table + (std::size_t) (y1 * side + x0) * width, *d = table + (std::size_t) (y1 * side + x1) * width;
    const std::size_t row = (std::size_t) t * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        write(x + row + i, patches[row + i] + bias[i] + (1 - dy) * ((1 - dx) * a[i] + dx * b[i]) + dy * ((1 - dx) * c[i] + dx * d[i]));
}

// cos, sin of the kHead / 2 rotated pairs: the first half turns with the row, the second with the column.
__global__ void rotary_k(float* table, int n, int gx, float theta) {
    constexpr int P = kHead / 2;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    int py, px;
    patch_of(t, gx, py, px);
    for (int j = 0; j < P; ++j) {
        float s, c;
        sincosf((float) (j < P / 2 ? py : px) * powf(theta, -2.0f * (float) (j % (P / 2)) / P), &s, &c);
        table[((std::size_t) t * P + j) * 2] = c;
        table[((std::size_t) t * P + j) * 2 + 1] = s;
    }
}

// The value of a product with its bias, whatever it was computed in.
struct FloatSource {
    const float *g, *bias;
    explicit FloatSource(const Product& p) : g(static_cast<const float*>(p.values)), bias(p.bias) {}
    __device__ __forceinline__ float operator()(std::size_t row, int column, int width) const { return g[row * width + column] + bias[column]; }
};
struct IntSource {
    const int* g;
    const float *bias, *scale, *act;
    explicit IntSource(const Product& p) : g(static_cast<const int*>(p.values)), bias(p.bias), scale(p.scale), act(p.act) {}
    __device__ __forceinline__ float operator()(std::size_t row, int column, int width) const {
        return (float) g[row * width + column] * (scale[column] * act[row]) + bias[column];
    }
};
template <class F>
void with_source(const Product& p, F&& launch) {
    if (p.scale) launch(IntSource(p)); else launch(FloatSource(p));
}

// The normalized values of one row, a warp a row.
template <int W, class T>
__device__ __forceinline__ void normalize(const T* xr, const float* w, const float* b, float eps, int lane, float (&v)[W / 32]) {
    constexpr int V = W / 32;
    float s = 0;
#pragma unroll
    for (int i = 0; i < V; ++i) { v[i] = read(xr + i * 32 + lane); s += v[i]; }
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mean = s / W;
    float q = 0;
#pragma unroll
    for (int i = 0; i < V; ++i) { const float d = v[i] - mean; q += d * d; }
#pragma unroll
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    const float inv = 1.0f / sqrtf(q / W + eps);
#pragma unroll
    for (int i = 0; i < V; ++i) v[i] = (v[i] - mean) * inv * w[i * 32 + lane] + b[i * 32 + lane];
}
// `width` is a multiple of 32.
template <int W, class T>
__global__ void layer_norm_k(const T* x, const float* w, const float* b, __half* y, int n, float eps) {
    constexpr int V = W / 32;
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= n) return;
    float v[V];
    normalize<W>(x + (std::size_t) row * W, w, b, eps, lane, v);
#pragma unroll
    for (int i = 0; i < V; ++i) y[(std::size_t) row * W + i * 32 + lane] = __float2half_rn(v[i]);
}

// W columns padded with zeros to whole blocks of the basis, in lanes of 32.
template <int W, int BLOCK> inline constexpr int kLaneRow = (W + BLOCK - 1) / BLOCK * BLOCK / 32;
// Rotate a row that a warp holds (element 32 i + lane), quantize it by its largest magnitude and store codes and scale.
template <int W, int BLOCK>
__device__ __forceinline__ void quantize_row(float (&v)[kLaneRow<W, BLOCK>], int row, int lane, const Quantized& out) {
    constexpr int V = kLaneRow<W, BLOCK>;
#pragma unroll
    for (int i = 0; i < V; ++i) v[i] *= out.signs[i * 32 + lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const float own = lane & o ? -1.0f : 1.0f;
#pragma unroll
        for (int i = 0; i < V; ++i) v[i] = own * v[i] + __shfl_xor_sync(0xffffffffu, v[i], o);
    }
#pragma unroll
    for (int o = 1; o < BLOCK / 32; o <<= 1)
#pragma unroll
        for (int i = 0; i < V; ++i)
            if (!(i & o)) { const float a = v[i], b = v[i + o]; v[i] = a + b; v[i + o] = a - b; }
    std::int8_t* codes = out.codes + (std::size_t) row * out.stride;
    float peak = 0;
#pragma unroll
    for (int i = 0; i < V; ++i) peak = fmaxf(peak, fabsf(v[i]));
#pragma unroll
    for (int o = 16; o; o >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, o));
    const float to = peak > 0 ? 127.0f / peak : 0.0f;
#pragma unroll
    for (int i = 0; i < V; ++i) codes[i * 32 + lane] = (std::int8_t) __float2int_rn(v[i] * to);
    if (lane == 0) out.act[row] = peak / (127.0f * sqrtf((float) BLOCK));
}

template <int W, int BLOCK, class T>
__global__ void quantize_norm_k(const T* x, const float* w, const float* b, Quantized out, int n, float eps) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= n) return;
    float v[W / 32];
    normalize<W>(x + (std::size_t) row * W, w, b, eps, lane, v);
    quantize_row<W, BLOCK>(v, row, lane, out);
}
template <int W, int BLOCK>
__global__ void quantize_rows_k(const __half* x, Quantized out, int n) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= n) return;
    float v[kLaneRow<W, BLOCK>];
#pragma unroll
    for (int i = 0; i < kLaneRow<W, BLOCK>; ++i) v[i] = i * 32 + lane < W ? __half2float(x[(std::size_t) row * W + i * 32 + lane]) : 0.0f;
    quantize_row<W, BLOCK>(v, row, lane, out);
}
// The product's own scales may lie where the new ones go: a row reads its scale before it writes it.
template <int W, int BLOCK, bool EXACT, class Source>
__global__ void quantize_gelu_k(Source g, Quantized out, int n) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= n) return;
    float v[kLaneRow<W, BLOCK>];
#pragma unroll
    for (int i = 0; i < kLaneRow<W, BLOCK>; ++i) {
        const int c = i * 32 + lane;
        const float value = c < W ? g(row, c, W) : 0.0f;        // GELU keeps the zero of the padding
        v[i] = EXACT ? gelu_erf(value) : gelu_tanh(value);
    }
    quantize_row<W, BLOCK>(v, row, lane, out);
}

template <class Source>
__global__ void split_k(Source g, const float* rotary, __half* q, __half* k, __half* v, int n,
                        int heads) {
    constexpr int P = kHead / 2;
    const int t = blockIdx.x, width = heads * kHead;
    const float* turn = rotary + (std::size_t) t * kHead;
    for (int i = threadIdx.x; i < 2 * heads * P; i += blockDim.x) {
        const int part = i / (heads * P), rem = i % (heads * P), head = rem / P, j = rem % P;
        const int base = part * width + head * kHead;
        const float a = g(t, base + j, 3 * width), b = g(t, base + j + P, 3 * width);
        const float c = turn[2 * j], s = turn[2 * j + 1];
        __half* to = (part == 0 ? q : k) + ((std::size_t) head * n + t) * kHeadRow;
        to[j] = __float2half_rn(a * c - b * s);
        to[j + P] = __float2half_rn(a * s + b * c);
    }
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        v[((std::size_t) (i / kHead) * n + t) * kHeadRow + i % kHead] = __float2half_rn(g(t, 2 * width + i, 3 * width));
}

template <class T, class Source>
__global__ void add_k(T* x, Source g, std::size_t total, int cols) {
    const std::size_t i = (std::size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) write(x + i, read(x + i) + g(i / cols, (int) (i % cols), cols));
}
enum class Store { GeluTanh, GeluExact, Plain };
template <Store S, class T, class Source>
__global__ void store_k(Source g, T* y, std::size_t total, int cols) {
    const std::size_t i = (std::size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float v = g(i / cols, (int) (i % cols), cols);
    if constexpr (S == Store::Plain) y[i] = __float2bfloat16_rn(v);
    else y[i] = __float2half_rn(S == Store::GeluTanh ? gelu_tanh(v) : gelu_erf(v));
}

// Epilogues of the fused products: v[i][j] is output column tile.row(i, j) of patch tile.token(j).
using ops::detail::FusedTile;

struct SplitPairs {
    const float* rotary;
    __half *q, *k, *v;
    float* levels;              // [heads] rises to the step of V's INT8 codes, its largest magnitude / 127; or null
    int n, heads;
    template <int G, int J>
    __device__ __forceinline__ void operator()(float (&g)[G][J], const FusedTile& tile) const {
        constexpr int P = kHead / 2;
        const auto place = [&](int i, int& part, int& head, int& j) {
            const int all = (tile.first_row / 16 + i) * 8 + (tile.lane >> 2), pair = all % (heads * P);
            part = all / (heads * P), head = pair / P, j = pair % P;
        };
        // All angles before the first use, whatever the part: a load behind a branch waits for the one before it.
        float2 turn[G][J / 2];
#pragma unroll
        for (int i = 0; i < G; ++i) {
            int part, head, j;
            place(i, part, head, j);
#pragma unroll
            for (int e = 0; e < J / 2; ++e) {
                const int t = tile.token(e / 2 * 4 + (e & 1));
                turn[i][e] = reinterpret_cast<const float2*>(rotary)[(std::size_t) (t < n ? t : n - 1) * P + j];
            }
        }
#pragma unroll
        for (int i = 0; i < G; ++i) {
            int part, head, j;
            place(i, part, head, j);
            if (part > 2) continue;
            __half* to = (part == 0 ? q : part == 1 ? k : v) + (std::size_t) head * n * kHeadRow + j;
            float peak = 0;
#pragma unroll
            for (int e = 0; e < J / 2; ++e) {
                const int at = e / 2 * 4 + (e & 1), t = tile.token(at);
                const float a = g[i][at], b = g[i][at + 2], c = part < 2 ? turn[i][e].x : 1.0f, s = part < 2 ? turn[i][e].y : 0.0f;
                const __half x = __float2half_rn(a * c - b * s), y = __float2half_rn(a * s + b * c);
                if (t >= n) continue;
                to[(std::size_t) t * kHeadRow] = x;
                to[(std::size_t) t * kHeadRow + P] = y;
                peak = fmaxf(peak, fmaxf(fabsf(__half2float(x)), fabsf(__half2float(y))));
            }
            if (part == 2 && levels) atomicMax(reinterpret_cast<int*>(levels + head), __float_as_int(peak / 127.0f));       // both >= 0
        }
    }
};
template <class F>
struct EachOutput {
    F store;
    template <int G, int J>
    __device__ __forceinline__ void operator()(float (&g)[G][J], const FusedTile& tile) const {
#pragma unroll
        for (int i = 0; i < G; ++i)
#pragma unroll
            for (int j = 0; j < J; ++j)
                if (tile.token(j) < tile.tokens && tile.row(i, j) < tile.rows)
                    store((std::size_t) tile.token(j) * tile.rows + tile.row(i, j), g[i][j]);
    }
};
// Reads every residual before it writes one: in turns, each read would wait for the write before it.
template <class T>
struct AddTo {
    T* x;
    template <int G, int J>
    __device__ __forceinline__ void operator()(float (&g)[G][J], const FusedTile& tile) const {
        T* at[J];
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const int token = tile.token(j);
            at[j] = x + (std::size_t) (token < tile.tokens ? token : tile.tokens - 1) * tile.rows;
        }
#pragma unroll
        for (int i = 0; i < G; ++i)
#pragma unroll
            for (int j = 0; j < J; ++j) {
                const int row = tile.row(i, j);
                g[i][j] += read(at[j] + (row < tile.rows ? row : tile.rows - 1));
            }
#pragma unroll
        for (int i = 0; i < G; ++i)
#pragma unroll
            for (int j = 0; j < J; ++j)
                if (tile.token(j) < tile.tokens && tile.row(i, j) < tile.rows) write(at[j] + tile.row(i, j), g[i][j]);
    }
};
template <bool EXACT>
struct GeluTo {
    __half* y;
    __device__ __forceinline__ void operator()(std::size_t at, float v) const { y[at] = __float2half_rn(EXACT ? gelu_erf(v) : gelu_tanh(v)); }
};
struct StoreTo {
    __nv_bfloat16* y;
    __device__ __forceinline__ void operator()(std::size_t at, float v) const { y[at] = __float2bfloat16_rn(v); }
};
// The fastest tiles measured on GA102 with 64 to 16,384 patches; the results do not depend on the tile.
template <class Epilogue>
void fused(const Fused& f, Epilogue epilogue, cudaStream_t s) {
    const ops::detail::FusedA8Operands p{reinterpret_cast<const signed char*>(f.activation), f.act, f.codes, f.states, f.scale, f.bias,
                                         f.n, f.rows, f.stride};
    if (f.n > 3000 && f.stride > 2048) ops::detail::launch_fused_a8<128, 128, 64, 64, 3, 64>(p, epilogue, s);
    else if (f.n > 3000) ops::detail::launch_fused_a8<128, 128, 64, 64, 2, 64>(p, epilogue, s);
    else if (f.n > 300 || f.states || f.rows > 2048) ops::detail::launch_fused_a8<128, 64, 32, 64>(p, epilogue, s);
    else ops::detail::launch_fused_a8<32, 128, 16, 64>(p, epilogue, s);
}

// The Hadamard matrix of order 12 (Paley, from the squares modulo 11): bit b of row a is set where the element is -1.
__device__ constexpr unsigned kPaley[12] = {0x000, 0xb8a, 0x716, 0xe2c, 0xc5a, 0x8b6, 0x16e, 0x2dc, 0x5b8, 0xb70, 0x6e2, 0xdc4};

// A head's row as INT8 codes, for the scores of `launch_attention_int8`: a query under its own scale, a key under that of its
// head, which a pass before finds. As in the text kernels, queries and keys turn into a Hadamard basis first, which spreads
// their peaks and leaves every score as it was. 72 is no power of two: the row is padded to the 96 columns its INT8 products
// take anyway, H8 x H12. A lane turns a whole row in its registers: spread over a warp, the shuffles take longer than memory.
enum class HeadScale { Row, Find, Head };
template <HeadScale S>
__global__ void quantize_heads_k(const __half* rows, std::int8_t* codes, float* scale, std::size_t n, std::size_t count) {
    static_assert(kCodeRow == 96 && kHead == 72 && kHeadRow == 80);
    constexpr float unit = 1.0f / (127.0f * 9.797958971132712f);         // the basis's norm is sqrt(96)
    const std::size_t row = (std::size_t) blockIdx.x * blockDim.x + threadIdx.x;
    float peak = 0;
    if (row < count) {
        float v[96];
#pragma unroll
        for (int i = 0; i < 80; i += 8) {
            const uint4 eight = reinterpret_cast<const uint4*>(rows + row * kHeadRow)[i / 8];
            const unsigned words[4] = {eight.x, eight.y, eight.z, eight.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const __half2 two = *reinterpret_cast<const __half2*>(&words[w]);
                v[i + 2 * w] = __low2float(two);
                v[i + 2 * w + 1] = __high2float(two);
            }
        }
#pragma unroll
        for (int b = 0; b < 72; b += 12) {              // H12: sums and differences of neighbours, six to an output
            float both[2][6];
#pragma unroll
            for (int c = 0; c < 6; ++c) both[0][c] = v[b + 2 * c] + v[b + 2 * c + 1], both[1][c] = v[b + 2 * c] - v[b + 2 * c + 1];
#pragma unroll
            for (int o = 0; o < 12; ++o) {
                float y = 0;
#pragma unroll
                for (int c = 0; c < 6; ++c) {
                    const int first = kPaley[2 * c] >> o & 1, second = kPaley[2 * c + 1] >> o & 1;
                    const float x = both[first ^ second][c];
                    y = c ? (first ? y - x : y + x) : (first ? -x : x);
                }
                v[b + o] = y;
            }
        }
#pragma unroll
        for (int o = 48; o >= 12; o /= 2)               // H8 of the twelves, of which the last two are zero
#pragma unroll
            for (int i = 0; i < 96; ++i)
                if (!(i / 12 & o / 12)) {
                    const float a = v[i], b = o == 48 && i >= 24 ? 0.0f : v[i + o];
                    v[i] = o == 48 && i >= 24 ? a : a + b;
                    v[i + o] = o == 48 && i >= 24 ? a : a - b;
                }
        if constexpr (S == HeadScale::Head) {
            peak = scale[row / n] * (1.0f / unit);
        } else {
#pragma unroll
            for (int i = 0; i < 96; ++i) peak = fmaxf(peak, fabsf(v[i]));
        }
        if constexpr (S == HeadScale::Row) scale[row] = peak * unit;
        if constexpr (S != HeadScale::Find) {
            const float to = peak > 0 ? 127.0f / peak : 0.0f;
#pragma unroll
            for (int i = 0; i < 96; i += 16) {
                unsigned words[4];
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const auto code = [&](int e) { return (unsigned) __float2int_rn(v[i + 4 * w + e] * to); };
                    words[w] = __byte_perm(__byte_perm(code(0), code(1), 0x0040), __byte_perm(code(2), code(3), 0x0040), 0x5410);
                }
                std::size_t at = row * kCodeRow + i;
                if constexpr (S == HeadScale::Head) {   // in tiles of 64 keys: [6][8][8 keys][16 columns]
                    const std::size_t head = row / n;
                    const int r = (int) (row % n);
                    at = (head * ((n + 63) / 64) + r / 64) * 64 * kCodeRow + (i / 16 * 8 + r % 64 / 8) * 128 + r % 8 * 16;
                }
                *reinterpret_cast<uint4*>(codes + at) = make_uint4(words[0], words[1], words[2], words[3]);
            }
        }
    }
    if constexpr (S == HeadScale::Find) {               // a warp's rows lie in two heads at most
        const std::size_t head = row / n, mine = (row - threadIdx.x % 32) / n;
        float here = head == mine ? peak : 0.0f;
#pragma unroll
        for (int o = 16; o; o >>= 1) here = fmaxf(here, __shfl_xor_sync(0xffffffffu, here, o));
        const bool other = head != mine && row < count;
        if (threadIdx.x % 32 == 0 && row < count) atomicMax(reinterpret_cast<int*>(scale + mine), __float_as_int(here * unit));         // both >= 0
        if (other) atomicMax(reinterpret_cast<int*>(scale + head), __float_as_int(peak * unit));
    }
}

unsigned blocks(std::size_t total, int per) { return (unsigned) ((total + per - 1) / per); }

} // namespace

void patches_to_float(const std::uint8_t* pixels, float* out, std::size_t count, cudaStream_t s) {
    patches_k<<<blocks(count, 256), 256, 0, s>>>(pixels, out, count);
}
void embed_finish(const float* patches, Residual x, const float* bias, const float* table, int side, int width, int n, int gx, int gy, cudaStream_t s) {
    with_rows(x, [&](auto* rows) { embed_k<<<n, 128, 0, s>>>(patches, rows, bias, table, side, width, gx, gy); });
}
void rotary_table(float* table, int n, int gx, float theta, cudaStream_t s) {
    rotary_k<<<blocks(n, 128), 128, 0, s>>>(table, n, gx, theta);
}
void layer_norm(Residual x, const float* w, const float* b, __half* y, int n, int, float eps, cudaStream_t s) {
    with_rows(x, [&](auto* rows) { layer_norm_k<1152><<<blocks(n, 4), 128, 0, s>>>(rows, w, b, y, n, eps); });        // the encoder checks the width
}
void split_qkv(const Product& p, const float* rotary, __half* q, __half* k, __half* v, int n, int heads, cudaStream_t s) {
    with_source(p, [&](auto g) { split_k<<<n, 256, 0, s>>>(g, rotary, q, k, v, n, heads); });
}
void attention(const __half* q, const __half* k, const __half* v, __half* out, int n, int heads, cudaStream_t s) {
    if (n < 640) launch_attention<kHead, kHeadRow, 16>(q, k, v, out, n, heads, s);      // too few queries to fill wider blocks
    else launch_attention<kHead, kHeadRow, 32>(q, k, v, out, n, heads, s);
}
void quantize_queries(const __half* rows, std::int8_t* codes, float* scale, int n, int heads, cudaStream_t s) {
    const std::size_t count = (std::size_t) heads * n;
    quantize_heads_k<HeadScale::Row><<<blocks(count, 128), 128, 0, s>>>(rows, codes, scale, n, count);
}
void quantize_keys(const __half* rows, std::int8_t* codes, float* scale, int n, int heads, cudaStream_t s) {
    const std::size_t count = (std::size_t) heads * n;
    cudaMemsetAsync(scale, 0, heads * sizeof(float), s);
    quantize_heads_k<HeadScale::Find><<<blocks(count, 128), 128, 0, s>>>(rows, codes, scale, n, count);
    quantize_heads_k<HeadScale::Head><<<blocks(count, 128), 128, 0, s>>>(rows, codes, scale, n, count);
}
void quantize_values(const __half* rows, std::int8_t* codes, const float* scale, int n, int heads, cudaStream_t s) {
    value_codes_k<<<dim3(blocks(n, 64), heads), 128, 0, s>>>(rows, reinterpret_cast<unsigned*>(codes), scale, n);
}
void attention_int8(const HeadCodes& q, const HeadCodes& k, const HeadCodes& v, __half* out, int n, int heads, cudaStream_t s) {
    launch_attention_int8(q, k, v, out, n, heads, s);
}
void add_product(Residual x, const Product& p, int n, int width, cudaStream_t s) {
    const std::size_t total = (std::size_t) n * width;
    with_rows(x, [&](auto* rows) { with_source(p, [&](auto g) { add_k<<<blocks(total, 256), 256, 0, s>>>(rows, g, total, width); }); });
}
void store_gelu(const Product& p, __half* y, int n, int width, bool exact, cudaStream_t s) {
    const std::size_t total = (std::size_t) n * width;
    with_source(p, [&](auto g) {
        if (exact) store_k<Store::GeluExact><<<blocks(total, 256), 256, 0, s>>>(g, y, total, width);
        else store_k<Store::GeluTanh><<<blocks(total, 256), 256, 0, s>>>(g, y, total, width);
    });
}
void store_product(const Product& p, __nv_bfloat16* y, int n, int width, cudaStream_t s) {
    const std::size_t total = (std::size_t) n * width;
    with_source(p, [&](auto g) { store_k<Store::Plain><<<blocks(total, 256), 256, 0, s>>>(g, y, total, width); });
}
void quantize_norm(Residual x, const float* w, const float* b, const Quantized& out, int n, float eps, cudaStream_t s) {
    with_rows(x, [&](auto* rows) { quantize_norm_k<1152, 128><<<blocks(n, 4), 128, 0, s>>>(rows, w, b, out, n, eps); });
}
void quantize_rows(const __half* x, const Quantized& out, int n, int width, cudaStream_t s) {       // the encoder checks the widths
    if (width == 1152) quantize_rows_k<1152, 128><<<blocks(n, 4), 128, 0, s>>>(x, out, n);
    else if (width == 4304) quantize_rows_k<4304, 128><<<blocks(n, 2), 64, 0, s>>>(x, out, n);
    else quantize_rows_k<4608, 512><<<blocks(n, 2), 64, 0, s>>>(x, out, n);
}
void quantize_gelu(const Product& p, const Quantized& out, int n, int width, cudaStream_t s) {
    with_source(p, [&](auto g) {
        if (width == 4304) quantize_gelu_k<4304, 128, false><<<blocks(n, 2), 64, 0, s>>>(g, out, n);
        else quantize_gelu_k<4608, 512, true><<<blocks(n, 2), 64, 0, s>>>(g, out, n);
    });
}
void fused_qkv(const Fused& f, const float* rotary, __half* q, __half* k, __half* v, float* levels, int heads, cudaStream_t s) {
    if (levels) cudaMemsetAsync(levels, 0, heads * sizeof(float), s);
    fused(f, SplitPairs{rotary, q, k, v, levels, f.n, heads}, s);
}
void fused_add(const Fused& f, Residual x, cudaStream_t s) { with_rows(x, [&](auto* rows) { fused(f, AddTo<std::remove_pointer_t<decltype(rows)>>{rows}, s); }); }
void fused_gelu(const Fused& f, __half* y, bool exact, cudaStream_t s) {
    if (exact) fused(f, EachOutput<GeluTo<true>>{{y}}, s); else fused(f, EachOutput<GeluTo<false>>{{y}}, s);
}
void fused_store(const Fused& f, __nv_bfloat16* y, cudaStream_t s) { fused(f, EachOutput<StoreTo>{{y}}, s); }

} // namespace shifter_native::vision
