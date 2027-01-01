#include "hip/hip_runtime.h"
// The sequence of a pass follows Basalt's CudaEncoder::run (MIT; see kernels.h): FP32 residual, FP16 rotated heads. The products run
// in our own tile (products.cuh); hipBLAS computes the `int8-blas` baseline.
#include "shifter/regions/shared/hip/vision/encoder.h"

#include "shifter/recipes/types/hip/native/core/buffer.h"
#include "shifter/recipes/types/hip/native/core/device.h"
#include "shifter/regions/shared/hip/vision/kernels.h"

#include <hipblas/hipblas.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>
#include <stdexcept>

namespace shifter_native::vision {
namespace {

constexpr std::size_t kAlign = 256, kBlasBytes = 32u << 20;
constexpr int kInt8Scores = 1500;        // patches from which INT8 attention gains more than quantizing its operands costs

bool in_tile(Arithmetic a) { return a != Arithmetic::Int8Blas; }            // the other one is a baseline for measurements
bool half_residual(Arithmetic a) { return a == Arithmetic::Int8 || a == Arithmetic::Packed; }
bool ends_with(const std::string& name, const char* end) {
    const std::string tail = end;
    return name.size() >= tail.size() && name.compare(name.size() - tail.size(), tail.size(), tail) == 0;
}
// Whether the matrix `v.blk.3.ffn_up` or `mm.0` is quantized: decided by its family for the whole tower.
bool quantized_matrix(const EncoderShape& s, Arithmetic a, const std::string& name) {
    return a != Arithmetic::Float && !s.exact.count(name.rfind("mm.", 0) == 0 ? "merger" : name.substr(name.rfind('.') + 1));
}
std::size_t up(std::size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }
std::size_t stride(std::size_t columns) { return (columns + 127) / 128 * 128; }

void blas_check(hipblasStatus_t status, const char* what) {
    if (status != HIPBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("vision encoder: ") + what + " failed with hipBLAS status " + std::to_string(status));
}

class CurrentDevice {
public:
    explicit CurrentDevice(int device) {
        CUDA_CHECK(hipGetDevice(&previous_));
        CUDA_CHECK(hipSetDevice(device));
    }
    ~CurrentDevice() { hipSetDevice(previous_); }
private:
    int previous_ = 0;
};

struct Slot {
    std::size_t offset = 0, bytes = 0;
    bool loaded = false;
};

std::map<std::string, Slot> weight_layout(const EncoderShape& s, Arithmetic arithmetic, std::size_t& total) {
    std::map<std::string, Slot> slots;
    total = 0;
    const auto add = [&](const std::string& name, std::size_t count, std::size_t element) {
        slots[name] = {total, count * element, false};
        total += up(count * element);
    };
    const std::size_t E = s.width, F = s.hidden, M = E * s.merge * s.merge, P = 3u * s.patch * s.patch;
    add("v.patch_embd.weight", E * P, in_tile(arithmetic) ? 2 : 4);
    add("v.patch_embd.bias", E, 4);
    add("v.position_embd.weight", E * s.table * s.table, 4);
    add("v.post_ln.weight", E, 4);
    add("v.post_ln.bias", E, 4);
    const auto matrix = [&](const std::string& name, std::size_t rows, std::size_t columns) {
        const bool int8 = quantized_matrix(s, arithmetic, name), packed = int8 && arithmetic == Arithmetic::Packed;
        const std::size_t codes = rows * stride(columns);
        if (int8) add(name + ".weight", packed ? codes / 2 : codes, 1); else add(name + ".weight", rows * columns, 2);
        if (packed) add(name + ".weight.states", codes / 16, 1);
        add(name + ".bias", rows, 4);
        if (int8) add(name + ".weight.scale", rows, 4);
        if (int8) add(name + ".weight.signs", stride(columns), 4);
    };
    matrix("mm.0", M, M);
    matrix("mm.2", s.output, M);
    for (int layer = 0; layer < s.layers; ++layer) {
        const auto base = "v.blk." + std::to_string(layer) + ".";
        for (const char* norm : {"ln1", "ln2"}) {
            add(base + norm + ".weight", E, 4);
            add(base + norm + ".bias", E, 4);
        }
        matrix(base + "attn_qkv", 3 * E, E);
        matrix(base + "attn_out", E, E);
        matrix(base + "ffn_up", F, E);
        matrix(base + "ffn_down", E, F);
    }
    return slots;
}

struct Scratch {
    std::size_t pixels, x, product, activation, act, codes, code_act, rotary, heads, head_codes, head_scales, out, blas, total;
    Scratch(const EncoderShape& s, Arithmetic arithmetic, std::size_t n) {
        const std::size_t E = s.width, F = s.hidden, P = 3u * s.patch * s.patch;
        std::size_t at = 0;
        const auto take = [&](std::size_t bytes) { const auto offset = at; at += up(bytes); return offset; };
        pixels = take(n * P);
        const bool fused = in_tile(arithmetic);
        x = take(n * E * (half_residual(arithmetic) ? 2 : 4));
        product = take(n * (fused ? E * 2 : std::max(3 * E, F) * 4));
        activation = take(n * std::max((P + E) * 4, std::max(E, stride(F)) * 2));
        act = take(n * 4);
        codes = take(fused ? n * stride(F) : 0);
        code_act = take(fused ? n * 4 : 0);
        rotary = take(n * kHead * 4);
        heads = take(3 * std::size_t(s.heads) * n * kHeadRow * 2);
        const bool int8 = half_residual(arithmetic);
        head_codes = take(std::max(s.heads * tile_bytes(n), int8 ? HeadCodes::code_bytes(n, s.heads) : 0));
        head_scales = take(int8 ? HeadCodes::scale_count(n, s.heads) * 4 : 0);
        out = take(n / (s.merge * s.merge) * s.output * 2);
        blas = take(kBlasBytes);
        total = at;
    }
};

} // namespace

struct Encoder::Memory {
    std::map<std::string, Slot> slots;
    DeviceBuffer weights, scratch;
    PinnedHostBuffer staging;
    std::vector<float> patch_sum;       // the two temporal slices of the patch weight, added: a still image fills both
    int patch_parts = 0;
    hipStream_t stream = nullptr;
    hipblasHandle_t blas = nullptr;
    hipEvent_t begin = nullptr, end = nullptr;
    int device;

    explicit Memory(int d) : device(d) {}
    ~Memory() {
        int previous = 0;
        hipGetDevice(&previous);
        hipSetDevice(device);
        if (stream) hipStreamSynchronize(stream);
        if (blas) hipblasDestroy(blas);
        if (begin) hipEventDestroy(begin);
        if (end) hipEventDestroy(end);
        if (stream) hipStreamDestroy(stream);
        weights = {};
        scratch = {};
        staging = {};
        hipSetDevice(previous);
    }
    template <class T>
    const T* weight(const std::string& name) {
        return reinterpret_cast<const T*>(static_cast<const std::byte*>(weights.data()) + slots.at(name).offset);
    }
};

std::size_t Encoder::weight_bytes(const EncoderShape& shape, Arithmetic arithmetic) {
    std::size_t total;
    weight_layout(shape, arithmetic, total);
    return total;
}
std::size_t Encoder::scratch_bytes(const EncoderShape& shape, Arithmetic arithmetic, int patches) {
    return Scratch(shape, arithmetic, patches).total;
}
std::size_t Encoder::bytes() const noexcept { return memory_->weights.size() + memory_->scratch.size(); }

Encoder::Encoder(const EncoderShape& s, Arithmetic arithmetic, int device, int patches, std::shared_ptr<AllocationBudget> budget)
    : shape_(s), arithmetic_(arithmetic), device_(device), patches_(patches), memory_(std::make_unique<Memory>(device)) {
    if (s.width != 1152 || s.heads * kHead != s.width || s.merge != 2 || s.layers < 1 || patches < 4 || patches % 4)
        throw std::invalid_argument("the HIP vision encoder runs towers of width 1152 with 16 heads and 2x2 merging");
    const CurrentDevice current(device);
    const AllocationBudgetScope scope(std::move(budget));
    std::size_t total;
    auto& m = *memory_;
    m.slots = weight_layout(s, arithmetic, total);
    m.weights = DeviceBuffer(Device::cuda(device), total);
    m.scratch = DeviceBuffer(Device::cuda(device), Scratch(s, arithmetic, patches).total);
    m.staging = PinnedHostBuffer(std::max<std::size_t>(std::size_t(patches) * 3 * s.patch * s.patch,
                                                       std::size_t(patches) / 4 * s.output * 2));
    CUDA_CHECK(hipStreamCreateWithFlags(&m.stream, hipStreamNonBlocking));
    CUDA_CHECK(hipEventCreate(&m.begin));
    CUDA_CHECK(hipEventCreateWithFlags(&m.end, hipEventBlockingSync));
    blas_check(hipblasCreate(&m.blas), "hipblasCreate");
    blas_check(hipblasSetStream(m.blas, m.stream), "hipblasSetStream");
    // The padding columns of the head rows stay zero: the kernels write the real ones only.
    CUDA_CHECK(hipMemsetAsync(m.scratch.data(), 0, m.scratch.size(), m.stream));
    CUDA_CHECK(hipStreamSynchronize(m.stream));
}

Encoder::~Encoder() = default;

void Encoder::load(const std::string& name, const void* data, std::size_t bytes) {
    auto& m = *memory_;
    const bool patch = name == "v.patch_embd.weight" || name == "v.patch_embd.weight.1";
    const auto found = m.slots.find(patch ? "v.patch_embd.weight" : name);
    const std::size_t expected = found == m.slots.end() ? 0 : patch && in_tile(arithmetic_) ? found->second.bytes * 2 : found->second.bytes;
    if (found == m.slots.end() || expected != bytes || (found->second.loaded && !patch))
        throw std::invalid_argument("vision weight " + name + " is unknown, repeated or has the wrong size");
    const CurrentDevice current(device_);
    std::vector<__half> halves;
    if (patch) {
        const auto* part = static_cast<const float*>(data);
        m.patch_sum.resize(bytes / 4);
        for (std::size_t i = 0; i < m.patch_sum.size(); ++i) m.patch_sum[i] += part[i];
        if (++m.patch_parts < 2) return;
        data = m.patch_sum.data();
        if (in_tile(arithmetic_)) {
            halves.resize(m.patch_sum.size());
            for (std::size_t i = 0; i < halves.size(); ++i) halves[i] = __float2half(m.patch_sum[i]);
            data = halves.data();
            bytes = halves.size() * 2;
        }
    }
    // The tile takes the rows of QKV in the order of rotated pairs (`fused_qkv`). Quantized ones come in that order.
    std::vector<std::byte> ordered;
    const bool qkv = ends_with(name, "attn_qkv.weight") || ends_with(name, "attn_qkv.bias");
    if (qkv && in_tile(arithmetic_) && !quantized_matrix(shape_, arithmetic_, name.substr(0, name.rfind('.')))) {
        const std::size_t rows = 3u * shape_.width, row = bytes / rows, half = kHead / 2;
        ordered.resize(bytes);
        for (std::size_t pair = 0; pair < rows / 2; ++pair)
            for (std::size_t second = 0; second < 2; ++second)
                std::memcpy(ordered.data() + (pair / 8 * 16 + pair % 8 + 8 * second) * row,
                            static_cast<const std::byte*>(data) + (pair / half * kHead + pair % half + half * second) * row, row);
        data = ordered.data();
    }
    m.weights.copy_from_host(data, bytes, found->second.offset);
    found->second.loaded = true;
}

void Encoder::finish_loading() {
    for (const auto& [name, slot] : memory_->slots)
        if (!slot.loaded) throw std::invalid_argument("vision weight " + name + " is missing");
    memory_->patch_sum = {};
}

void Encoder::encode(const std::uint8_t* pixels, int rows, int columns, std::uint16_t* out) {
    if (rows < 2 || columns < 2 || rows % 2 || columns % 2 || std::int64_t(rows) * columns > patches_)
        throw std::invalid_argument("the image is outside the vision encoder's size");
    auto& m = *memory_;
    const CurrentDevice current(device_);
    const int n = rows * columns, merged = n / 4, E = shape_.width, F = shape_.hidden, M = E * 4, P = 3 * shape_.patch * shape_.patch;
    const Scratch at(shape_, arithmetic_, patches_);
    auto* base = static_cast<std::byte*>(m.scratch.data());
    auto* bytes = reinterpret_cast<std::uint8_t*>(base + at.pixels);
    auto *g = reinterpret_cast<float*>(base + at.product),
         *rotary = reinterpret_cast<float*>(base + at.rotary);
    const Residual x{base + at.x, half_residual(arithmetic_)};
    auto* a = reinterpret_cast<__half*>(base + at.activation);
    auto* result = reinterpret_cast<__hip_bfloat16*>(base + at.out);
    auto* q = reinterpret_cast<__half*>(base + at.heads);
    auto *k = q + std::size_t(shape_.heads) * patches_ * kHeadRow, *v = k + std::size_t(shape_.heads) * patches_ * kHeadRow;
    // Rows on their way to being quantized: the product's place is free then.
    auto* heads_out = reinterpret_cast<__half*>(g);
    const auto s = m.stream;
    blas_check(hipblasSetWorkspace(m.blas, base + at.blas, kBlasBytes), "hipblasSetWorkspace");
    // Y[count][to] = X[count][from] W[to][from]^T
    const auto product = [&](const void* input, const void* w, hipDataType type, int count, int to, int from) {
        const float one = 1, zero = 0;
        const std::int32_t whole = 1, none = 0;
        const bool int8 = type == HIP_R_8I;
        const int span = int8 ? int(stride(from)) : from;
        blas_check(hipblasGemmEx(m.blas, HIPBLAS_OP_T, HIPBLAS_OP_N, to, count, from, int8 ? (const void*) &whole : &one, w, type, span, input, type,
                                 span, int8 ? (const void*) &none : &zero, g, int8 ? HIP_R_32I : HIP_R_32F, to,
                                 int8 ? HIPBLAS_COMPUTE_32I : HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "hipblasGemmEx");
    };
    const bool fused = in_tile(arithmetic_);
    const auto quantizes = [&](const std::string& name) { return quantized_matrix(shape_, arithmetic_, name); };
    auto* act = reinterpret_cast<float*>(base + at.act);
    // The hipBLAS product of the activations at `a` with a matrix of the file.
    const auto multiply = [&](const std::string& name, int count, int to, int from, bool int8) {
        product(a, m.weight<std::byte>(name + ".weight"), int8 ? HIP_R_8I : HIP_R_16F, count, to, from);
        Product result{g, m.weight<float>(name + ".bias")};
        if (int8) result.scale = m.weight<float>(name + ".weight.scale"), result.act = act;
        return result;
    };
    // Where the input of a matrix goes, quantized or not: to `a` or beside it.
    const auto quantized = [&](const std::string& name, int from, bool beside = false) {
        return Quantized{quantizes(name) ? m.weight<float>(name + ".weight.signs") : nullptr,
                         beside ? reinterpret_cast<std::int8_t*>(base + at.codes) : reinterpret_cast<std::int8_t*>(a),
                         beside ? reinterpret_cast<float*>(base + at.code_act) : act, quantizes(name) ? int(stride(from)) : from};
    };
    // The operands of a fused product with the codes, or the FP16 rows, at `x`.
    const auto operands = [&](const std::string& name, const Quantized& x, int count, int to) {
        const auto weight = name + ".weight";
        if (!quantizes(name)) return Fused{x.codes, nullptr, m.weight<std::uint8_t>(weight), nullptr, nullptr, m.weight<float>(name + ".bias"), count, to, x.stride};
        return Fused{x.codes, x.act, m.weight<std::uint8_t>(weight),
                     arithmetic_ == Arithmetic::Packed ? m.weight<std::uint8_t>(weight + ".states") : nullptr,
                     m.weight<float>(weight + ".scale"), m.weight<float>(name + ".bias"), count, to, x.stride};
    };
    // The normalized residual at `to`, quantized for the matrix that reads it if that has signs.
    const auto norm = [&](const std::string& name, const Quantized& to) {
        const auto *w = m.weight<float>(name + ".weight"), *b = m.weight<float>(name + ".bias");
        if (to.signs) quantize_norm(x, w, b, to, n, shape_.eps, s);
        else layer_norm(x, w, b, reinterpret_cast<__half*>(to.codes), n, E, shape_.eps, s);
    };
    // x += the product of the input at `from` (or, in hipBLAS, at `a`) with a matrix.
    const auto add = [&](const std::string& name, const Quantized& from, int columns) {
        if (fused) return fused_add(operands(name, from, n, E), x, s);
        add_product(x, multiply(name, n, E, columns, quantizes(name)), n, E, s);
    };
    costs_.clear();
    auto since = std::chrono::steady_clock::now();
    const auto mark = [&](const char* what) {           // only when profiling: every step then ends in a synchronization
        if (!profiling_) return;
        CUDA_CHECK(hipStreamSynchronize(s));
        const auto now = std::chrono::steady_clock::now();
        costs_[what] += std::chrono::duration<double>(now - since).count();
        since = now;
    };
    const auto tap = [&](int layer) {
        if (!tap_ || tap_layer_ != layer) return;
        const std::size_t count = std::size_t(n) * E;
        CUDA_CHECK(hipMemcpyAsync(tap_, x.rows, count * (x.half ? 2 : 4), hipMemcpyDeviceToHost, s));
        CUDA_CHECK(hipStreamSynchronize(s));
        if (x.half)                                     // widened in place, from the end
            for (std::size_t i = count; i-- > 0;) {
                __half value;
                std::memcpy(&value, reinterpret_cast<const std::byte*>(tap_) + i * 2, 2);
                tap_[i] = __half2float(value);
            }
    };
    try {
        std::memcpy(m.staging.data(), pixels, std::size_t(n) * P);
        CUDA_CHECK(hipMemcpyAsync(bytes, m.staging.data(), std::size_t(n) * P, hipMemcpyHostToDevice, s));
        mark("upload");
        CUDA_CHECK(hipEventRecord(m.begin, s));
        // The patch product reads its rows from the activations' place and leaves its result behind them.
        auto *patches = reinterpret_cast<float*>(a), *embedded = patches + std::size_t(n) * P;
        if (fused) {
            fused_patches(bytes, a, m.weight<std::uint8_t>("v.patch_embd.weight"), m.weight<float>("v.patch_embd.bias"), embedded, n, E, P, s);
        } else {
            patches_to_float(bytes, patches, std::size_t(n) * P, s);
            std::swap(g, embedded);
            product(patches, m.weight<float>("v.patch_embd.weight"), HIP_R_32F, n, E, P);
            std::swap(g, embedded);
        }
        embed_finish(embedded, x, fused ? nullptr : m.weight<float>("v.patch_embd.bias"), m.weight<float>("v.position_embd.weight"), shape_.table, E, n,
                     columns, rows, s);
        rotary_table(rotary, n, columns, shape_.theta, s);
        mark("patches");
        tap(-1);
        for (int layer = 0; layer < shape_.layers; ++layer) {
            const auto name = "v.blk." + std::to_string(layer) + ".";
            const auto qkv = name + "attn_qkv", out = name + "attn_out", up = name + "ffn_up", down = name + "ffn_down";
            const auto rotated = quantized(qkv, E), projected = quantized(out, E);
            norm(name + "ln1", rotated);
            mark("norm");
            const bool int8_scores = shape_.int8_scores && quantizes(qkv) && fused && n >= kInt8Scores;
            const HeadCodes codes(reinterpret_cast<std::int8_t*>(base + at.head_codes), reinterpret_cast<float*>(base + at.head_scales), n, shape_.heads);
            if (fused) fused_qkv(operands(qkv, rotated, n, 3 * E), rotary, q, k, v, int8_scores ? codes.levels : nullptr, shape_.heads, s);
            else split_qkv(multiply(qkv, n, 3 * E, E, quantizes(qkv)), rotary, q, k, v, n, shape_.heads, s);
            mark("qkv");
            auto* attended = quantizes(out) ? heads_out : a;
            if (int8_scores) {
                quantize_heads(q, k, v, codes, n, shape_.heads, s);
                mark("head_codes");
                attention_int8(codes, attended, n, shape_.heads, s);
            } else {
                attention(q, k, v, reinterpret_cast<__half*>(base + at.head_codes), attended, n, shape_.heads, s);
            }
            mark("attention");
            if (quantizes(out)) quantize_rows(attended, projected, n, E, s);
            add(out, projected, E);
            mark("attn_out");
            const auto risen = quantized(up, E, fused), hidden = quantized(down, F, fused && quantizes(down));
            norm(name + "ln2", risen);
            mark("norm");
            if (fused) {
                fused_gelu(operands(up, risen, n, F), a, false, s);
                mark("ffn_up");
                if (quantizes(down)) quantize_rows(a, hidden, n, F, s);
            } else {
                const auto risen_product = multiply(up, n, F, E, quantizes(up));
                if (quantizes(down)) quantize_gelu(risen_product, hidden, n, F, s);
                else store_gelu(risen_product, a, n, F, false, s);
            }
            mark(!quantizes(down) ? "ffn_up" : "ffn_quantize");
            add(down, hidden, F);
            mark("ffn_down");
            tap(layer);
        }
        const int R = shape_.output;
        const bool first8 = quantizes("mm.0"), second8 = quantizes("mm.2");
        const auto first = quantized("mm.0", M, fused), second = quantized("mm.2", M);
        layer_norm(x, m.weight<float>("v.post_ln.weight"), m.weight<float>("v.post_ln.bias"), first8 ? heads_out : reinterpret_cast<__half*>(first.codes), n, E, shape_.eps, s);
        if (first8) quantize_rows(heads_out, first, merged, M, s);
        if (fused) {
            fused_gelu(operands("mm.0", first, merged, M), second8 ? heads_out : a, true, s);
            if (second8) quantize_rows(heads_out, second, merged, M, s);
        } else {
            const auto middle = multiply("mm.0", merged, M, M, first8);
            if (second8) quantize_gelu(middle, second, merged, M, s); else store_gelu(middle, a, merged, M, true, s);
        }
        if (fused) fused_store(operands("mm.2", second, merged, R), result, s);
        else store_product(multiply("mm.2", merged, R, M, second8), result, merged, R, s);
        mark("merger");
        CUDA_CHECK(hipEventRecord(m.end, s));
        const std::size_t size = std::size_t(merged) * shape_.output * 2;
        CUDA_CHECK(hipMemcpyAsync(m.staging.data(), result, size, hipMemcpyDeviceToHost, s));
        CUDA_CHECK(hipStreamSynchronize(s));
        CUDA_CHECK(hipGetLastError());
        std::memcpy(out, m.staging.data(), size);
        float ms = 0;
        CUDA_CHECK(hipEventElapsedTime(&ms, m.begin, m.end));
        seconds_ = ms * 1e-3;
    } catch (...) {
        hipStreamSynchronize(s);       // nothing of a failed image may still run when its memory is reused
        hipGetLastError();
        throw;
    }
}

} // namespace shifter_native::vision
