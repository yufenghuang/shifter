#include "hip/hip_runtime.h"
// Adapted from Basalt (MIT); see kernels.h.
#include "shifter/regions/shared/hip/vision/kernels.h"

namespace shifter_native::vision {
namespace {

__device__ __forceinline__ float power_of_two(float x) { return __builtin_amdgcn_exp2f(x); }

__device__ __forceinline__ float gelu_tanh(float x) {
    // (1 + tanh u) / 2 = 1 / (1 + 2^(-2 u log2 e)), without the branches of tanhf
    return x * __builtin_amdgcn_rcpf(1.0f + power_of_two(-2.302208198144325f * x * (1.0f + 0.044715f * x * x)));
}
__device__ __forceinline__ float gelu_erf(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f)); }

} // namespace
} // namespace shifter_native::vision

#include "shifter/regions/shared/hip/vision/attention_wmma.cuh"

namespace shifter_native::vision {
namespace {

__device__ __forceinline__ float read(const float* x) { return *x; }
__device__ __forceinline__ float read(const __half* x) { return __half2float(*x); }
__device__ __forceinline__ void write(float* x, float v) { *x = v; }
__device__ __forceinline__ void write(__half* x, float v) { *x = __float2half_rn(v); }

template <class T>
__global__ void patches_k(const std::uint8_t* pixels, T* out, std::size_t count) {
    const std::size_t i = (std::size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) write(out + i, (float) pixels[i] / 127.5f - 1.0f);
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
        write(x + row + i, patches[row + i] + (bias ? bias[i] : 0.0f) + (1 - dy) * ((1 - dx) * a[i] + dx * b[i]) + dy * ((1 - dx) * c[i] + dx * d[i]));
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
template <int W, int BLOCK, int V>
__device__ __forceinline__ void quantize_row(float (&v)[V], int row, int lane, const Quantized& out) {
    static_assert(V == kLaneRow<W, BLOCK>);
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

unsigned blocks(std::size_t total, int per) { return (unsigned) ((total + per - 1) / per); }

} // namespace

void patches_to_float(const std::uint8_t* pixels, float* out, std::size_t count, hipStream_t s) {
    patches_k<<<blocks(count, 256), 256, 0, s>>>(pixels, out, count);
}
void embed_finish(const float* patches, Residual x, const float* bias, const float* table, int side, int width, int n, int gx, int gy, hipStream_t s) {
    with_rows(x, [&](auto* rows) { embed_k<<<n, 128, 0, s>>>(patches, rows, bias, table, side, width, gx, gy); });
}
void rotary_table(float* table, int n, int gx, float theta, hipStream_t s) {
    rotary_k<<<blocks(n, 128), 128, 0, s>>>(table, n, gx, theta);
}
void layer_norm(Residual x, const float* w, const float* b, __half* y, int n, int, float eps, hipStream_t s) {
    with_rows(x, [&](auto* rows) { layer_norm_k<1152><<<blocks(n, 4), 128, 0, s>>>(rows, w, b, y, n, eps); });        // the encoder checks the width
}
void split_qkv(const Product& p, const float* rotary, __half* q, __half* k, __half* v, int n, int heads, hipStream_t s) {
    with_source(p, [&](auto g) { split_k<<<n, 256, 0, s>>>(g, rotary, q, k, v, n, heads); });
}
void attention(const __half* q, const __half* k, const __half* v, __half* tiles, __half* out, int n, int heads, hipStream_t s) {
    value_tiles_k<<<dim3(key_tiles(n), heads), kKeys, 0, s>>>(v, tiles, n);
    const float scale = 1.4426950408889634f / sqrtf((float) kHead);
    if (n < 768) attention_half_k<8><<<dim3(blocks(n, 128), heads), 256, 0, s>>>(q, k, tiles, out, n, heads, scale);      // too few queries to fill wider blocks
    else attention_half_k<16><<<dim3(blocks(n, 256), heads), 512, 0, s>>>(q, k, tiles, out, n, heads, scale);
}
void quantize_heads(const __half* q, const __half* k, const __half* v, const HeadCodes& c, int n, int heads, hipStream_t s) {
    hipMemsetAsync(c.peaks, 0, 2 * heads * sizeof(float), s);
    query_codes_k<<<dim3(blocks(n, 128), heads), 128, 0, s>>>(q, k, c.q, c.act, c.peaks, n);
    key_value_codes_k<<<dim3(key_tiles(n), heads), kKeys, 0, s>>>(k, v, c.k, c.v, c.peaks, c.levels, reinterpret_cast<HeadScales*>(c.scales), n);
}
void attention_int8(const HeadCodes& c, __half* out, int n, int heads, hipStream_t s) {
    const int limit = min(4 * n, 32768);        // the average weight is four units, or fewer from 8,192 patches on
    attention_codes_k<8, 2><<<dim3(blocks(n, 256), heads), 256, 0, s>>>(c.q, c.act, c.k, c.v, reinterpret_cast<const HeadScales*>(c.scales), out, n, heads,
                                                                        1.4426950408889634f / sqrtf((float) kHead), limit);
}
void add_product(Residual x, const Product& p, int n, int width, hipStream_t s) {
    const std::size_t total = (std::size_t) n * width;
    with_rows(x, [&](auto* rows) { with_source(p, [&](auto g) { add_k<<<blocks(total, 256), 256, 0, s>>>(rows, g, total, width); }); });
}
void store_gelu(const Product& p, __half* y, int n, int width, bool exact, hipStream_t s) {
    const std::size_t total = (std::size_t) n * width;
    with_source(p, [&](auto g) {
        if (exact) store_k<Store::GeluExact><<<blocks(total, 256), 256, 0, s>>>(g, y, total, width);
        else store_k<Store::GeluTanh><<<blocks(total, 256), 256, 0, s>>>(g, y, total, width);
    });
}
void store_product(const Product& p, __hip_bfloat16* y, int n, int width, hipStream_t s) {
    const std::size_t total = (std::size_t) n * width;
    with_source(p, [&](auto g) { store_k<Store::Plain><<<blocks(total, 256), 256, 0, s>>>(g, y, total, width); });
}
void quantize_norm(Residual x, const float* w, const float* b, const Quantized& out, int n, float eps, hipStream_t s) {
    with_rows(x, [&](auto* rows) { quantize_norm_k<1152, 128><<<blocks(n, 4), 128, 0, s>>>(rows, w, b, out, n, eps); });
}
void quantize_rows(const __half* x, const Quantized& out, int n, int width, hipStream_t s) {       // the encoder checks the widths
    if (width == 1152) quantize_rows_k<1152, 128><<<blocks(n, 4), 128, 0, s>>>(x, out, n);
    else if (width == 4304) quantize_rows_k<4304, 128><<<blocks(n, 2), 64, 0, s>>>(x, out, n);
    else quantize_rows_k<4608, 512><<<blocks(n, 2), 64, 0, s>>>(x, out, n);
}
void quantize_gelu(const Product& p, const Quantized& out, int n, int width, hipStream_t s) {
    with_source(p, [&](auto g) {
        if (width == 4304) quantize_gelu_k<4304, 128, false><<<blocks(n, 2), 64, 0, s>>>(g, out, n);
        else quantize_gelu_k<4608, 512, true><<<blocks(n, 2), 64, 0, s>>>(g, out, n);
    });
}
template <class Epilogue>
void fused(const Fused& f, Epilogue epilogue, hipStream_t s) {
    launch_product(!f.scale ? Codes::Half : f.states ? Codes::Sq4 : Codes::Int8,
                   {f.activation, f.act, f.codes, f.states, f.scale, f.bias, f.n, f.rows, f.stride}, epilogue, s);
}
void fused_qkv(const Fused& f, const float* rotary, __half* q, __half* k, __half* v, float* levels, int heads, hipStream_t s) {
    if (levels) hipMemsetAsync(levels, 0, heads * sizeof(float), s);
    fused(f, SplitPairs{rotary, q, k, v, levels, f.n, heads}, s);
}
void fused_patches(const std::uint8_t* pixels, __half* rows, const std::uint8_t* weight, const float* bias, float* out, int n, int width,
                   int columns, hipStream_t s) {
    const std::size_t count = (std::size_t) n * columns;
    patches_k<<<blocks(count, 256), 256, 0, s>>>(pixels, rows, count);
    fused({rows, nullptr, weight, nullptr, nullptr, bias, n, width, columns}, StoreWide{out, width}, s);
}
void fused_add(const Fused& f, Residual x, hipStream_t s) {
    with_rows(x, [&](auto* rows) { fused(f, AddTo<std::remove_pointer_t<decltype(rows)>>{rows, f.rows}, s); });
}
void fused_gelu(const Fused& f, __half* y, bool exact, hipStream_t s) {
    if (exact) fused(f, GeluTo<true>{y, f.rows}, s); else fused(f, GeluTo<false>{y, f.rows}, s);
}
void fused_store(const Fused& f, __hip_bfloat16* y, hipStream_t s) { fused(f, StoreTo{y, f.rows}, s); }

} // namespace shifter_native::vision
