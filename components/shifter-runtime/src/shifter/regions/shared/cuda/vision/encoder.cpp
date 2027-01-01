// The sequence of a pass follows Basalt's CudaEncoder::run (MIT; see kernels.h): FP32 residual, products through cuBLAS
// with a fixed workspace, FP16 rotated heads, FP32 patch product. Quantized products run in the fused A8 tile instead.
#include "shifter/regions/shared/cuda/vision/encoder.h"

#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/regions/shared/cuda/vision/kernels.h"

#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>
#include <stdexcept>

namespace shifter_native::vision {
namespace {

constexpr std::size_t kAlign = 256, kBlasBytes = 32u << 20;
constexpr int kInt8Scores = 1500;        // patches from which INT8 attention gains more than quantizing its operands costs

bool in_tile(Arithmetic a) { return a == Arithmetic::Int8 || a == Arithmetic::Packed; }
// Whether the matrix `v.blk.3.ffn_up` or `mm.0` is quantized: decided by its family for the whole tower.
bool quantized_matrix(const EncoderShape& s, Arithmetic a, const std::string& name) {
    return a != Arithmetic::Float && !s.exact.count(name.rfind("mm.", 0) == 0 ? "merger" : name.substr(name.rfind('.') + 1));
}
std::size_t up(std::size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }
std::size_t stride(std::size_t columns) { return (columns + 127) / 128 * 128; }

void blas_check(cublasStatus_t status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("vision encoder: ") + what + " failed with cuBLAS status " + std::to_string(status));
}

class CurrentDevice {
public:
    explicit CurrentDevice(int device) {
        CUDA_CHECK(cudaGetDevice(&previous_));
        CUDA_CHECK(cudaSetDevice(device));
    }
    ~CurrentDevice() { cudaSetDevice(previous_); }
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
    add("v.patch_embd.weight", E * P, 4);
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
        x = take(n * E * (fused ? 2 : 4));
        const bool blas_products = !fused || !s.exact.empty();
        product = take(n * (blas_products ? std::max(3 * E, F) * 4 : E * 2));
        activation = take(n * std::max((P + E) * 4, std::max(E, stride(F)) * 2));
        act = take(n * 4);
        codes = take(fused ? n * stride(F) : 0);
        code_act = take(fused ? n * 4 : 0);
        rotary = take(n * kHead * 4);
        heads = take(3 * std::size_t(s.heads) * n * kHeadRow * 2);
        head_codes = take(fused ? std::size_t(s.heads) * (n * kCodeRow + key_bytes(n) + value_bytes(n)) : 0);
        head_scales = take(fused ? std::size_t(s.heads) * (n + 2) * 4 : 0);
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
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    cudaEvent_t begin = nullptr, end = nullptr;
    int device;

    explicit Memory(int d) : device(d) {}
    ~Memory() {
        int previous = 0;
        cudaGetDevice(&previous);
        cudaSetDevice(device);
        if (stream) cudaStreamSynchronize(stream);
        if (blas) cublasDestroy(blas);
        if (begin) cudaEventDestroy(begin);
        if (end) cudaEventDestroy(end);
        if (stream) cudaStreamDestroy(stream);
        weights = {};
        scratch = {};
        staging = {};
        cudaSetDevice(previous);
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
        throw std::invalid_argument("the CUDA vision encoder runs towers of width 1152 with 16 heads and 2x2 merging");
    const CurrentDevice current(device);
    const AllocationBudgetScope scope(std::move(budget));
    std::size_t total;
    auto& m = *memory_;
    m.slots = weight_layout(s, arithmetic, total);
    m.weights = DeviceBuffer(Device::cuda(device), total);
    m.scratch = DeviceBuffer(Device::cuda(device), Scratch(s, arithmetic, patches).total);
    m.staging = PinnedHostBuffer(std::max<std::size_t>(std::size_t(patches) * 3 * s.patch * s.patch,
                                                       std::size_t(patches) / 4 * s.output * 2));
    CUDA_CHECK(cudaStreamCreateWithFlags(&m.stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreate(&m.begin));
    CUDA_CHECK(cudaEventCreateWithFlags(&m.end, cudaEventBlockingSync));
    blas_check(cublasCreate(&m.blas), "cublasCreate");
    blas_check(cublasSetStream(m.blas, m.stream), "cublasSetStream");
    // The padding columns of the head rows stay zero: the kernels write the real ones only.
    CUDA_CHECK(cudaMemsetAsync(m.scratch.data(), 0, m.scratch.size(), m.stream));
    CUDA_CHECK(cudaStreamSynchronize(m.stream));
}

Encoder::~Encoder() = default;

void Encoder::load(const std::string& name, const void* data, std::size_t bytes) {
    auto& m = *memory_;
    const bool patch = name == "v.patch_embd.weight" || name == "v.patch_embd.weight.1";
    const auto found = m.slots.find(patch ? "v.patch_embd.weight" : name);
    if (found == m.slots.end() || found->second.bytes != bytes || (found->second.loaded && !patch))
        throw std::invalid_argument("vision weight " + name + " is unknown, repeated or has the wrong size");
    const CurrentDevice current(device_);
    if (patch) {
        const auto* part = static_cast<const float*>(data);
        m.patch_sum.resize(bytes / 4);
        for (std::size_t i = 0; i < m.patch_sum.size(); ++i) m.patch_sum[i] += part[i];
        if (++m.patch_parts < 2) return;
        data = m.patch_sum.data();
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
    const Residual x{base + at.x, in_tile(arithmetic_)};
    auto* a = reinterpret_cast<__half*>(base + at.activation);
    auto* result = reinterpret_cast<__nv_bfloat16*>(base + at.out);
    auto* q = reinterpret_cast<__half*>(base + at.heads);
    auto *k = q + std::size_t(shape_.heads) * patches_ * kHeadRow, *v = k + std::size_t(shape_.heads) * patches_ * kHeadRow;
    // Rows on their way to being quantized: the product's place is free then.
    auto* heads_out = reinterpret_cast<__half*>(g);
    const auto s = m.stream;
    blas_check(cublasSetWorkspace(m.blas, base + at.blas, kBlasBytes), "cublasSetWorkspace");
    // Y[count][to] = X[count][from] W[to][from]^T
    const auto product = [&](const void* input, const void* w, cudaDataType_t type, int count, int to, int from) {
        const float one = 1, zero = 0;
        const std::int32_t whole = 1, none = 0;
        const bool int8 = type == CUDA_R_8I;
        const int span = int8 ? int(stride(from)) : from;
        // From 4200 to 8192 rows cuBLAS computes FFN down at 76-79 TFLOPS on GA102, and at 91-104 in pieces of 2048.
        const int piece = type == CUDA_R_16F && from > 2 * to && count > 4200 && count <= 8192 ? 2048 : count;
        for (int row = 0; row < count; row += piece)
            blas_check(cublasGemmEx(m.blas, CUBLAS_OP_T, CUBLAS_OP_N, to, std::min(piece, count - row), from,
                                    int8 ? (const void*) &whole : &one, w, type, span,
                                    static_cast<const std::byte*>(input) + std::size_t(row) * span * (int8 ? 1 : type == CUDA_R_16F ? 2 : 4),
                                    type, span, int8 ? (const void*) &none : &zero, g + std::size_t(row) * to,
                                    int8 ? CUDA_R_32I : CUDA_R_32F, to, int8 ? CUBLAS_COMPUTE_32I : CUBLAS_COMPUTE_32F,
                                    CUBLAS_GEMM_DEFAULT), "cublasGemmEx");
    };
    const bool fused = in_tile(arithmetic_);
    const auto quantizes = [&](const std::string& name) { return quantized_matrix(shape_, arithmetic_, name); };
    auto* act = reinterpret_cast<float*>(base + at.act);
    // The cuBLAS product of the activations at `a` with a matrix of the file.
    const auto multiply = [&](const std::string& name, int count, int to, int from, bool int8) {
        product(a, m.weight<std::byte>(name + ".weight"), int8 ? CUDA_R_8I : CUDA_R_16F, count, to, from);
        Product result{g, m.weight<float>(name + ".bias")};
        if (int8) result.scale = m.weight<float>(name + ".weight.scale"), result.act = act;
        return result;
    };
    // Where the input of a matrix goes when it is quantized: beside or in the place of its FP16 values.
    const auto quantized = [&](const std::string& name, int from, bool beside = false) {
        return Quantized{quantizes(name) ? m.weight<float>(name + ".weight.signs") : nullptr,
                         beside ? reinterpret_cast<std::int8_t*>(base + at.codes) : reinterpret_cast<std::int8_t*>(a),
                         beside ? reinterpret_cast<float*>(base + at.code_act) : act, int(stride(from))};
    };
    // The operands of a fused product with the codes at `x`.
    const auto operands = [&](const std::string& name, const Quantized& x, int count, int to) {
        const auto weight = name + ".weight";
        return Fused{x.codes, x.act, m.weight<std::uint8_t>(weight),
                     arithmetic_ == Arithmetic::Packed ? m.weight<std::uint8_t>(weight + ".states") : nullptr,
                     m.weight<float>(weight + ".scale"), m.weight<float>(name + ".bias"), count, to, x.stride};
    };
    // The normalized residual at `a`, or quantized at `to` for the matrix that reads it.
    const auto norm = [&](const std::string& name, const Quantized* to) {
        const auto *w = m.weight<float>(name + ".weight"), *b = m.weight<float>(name + ".bias");
        if (to) quantize_norm(x, w, b, *to, n, shape_.eps, s);
        else layer_norm(x, w, b, a, n, E, shape_.eps, s);
    };
    // x += the product of the input at `from` (or, in cuBLAS, at `a`) with a matrix.
    const auto add = [&](const std::string& name, const Quantized& from, int columns) {
        const bool int8 = quantizes(name);
        if (int8 && fused) return fused_add(operands(name, from, n, E), x, s);
        add_product(x, multiply(name, n, E, columns, int8), n, E, s);
    };
    costs_.clear();
    auto since = std::chrono::steady_clock::now();
    const auto mark = [&](const char* what) {           // only when profiling: every step then ends in a synchronization
        if (!profiling_) return;
        CUDA_CHECK(cudaStreamSynchronize(s));
        const auto now = std::chrono::steady_clock::now();
        costs_[what] += std::chrono::duration<double>(now - since).count();
        since = now;
    };
    const auto tap = [&](int layer) {
        if (!tap_ || tap_layer_ != layer) return;
        const std::size_t count = std::size_t(n) * E;
        CUDA_CHECK(cudaMemcpyAsync(tap_, x.rows, count * (x.half ? 2 : 4), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        if (x.half)                                     // widened in place, from the end
            for (std::size_t i = count; i-- > 0;) {
                __half value;
                std::memcpy(&value, reinterpret_cast<const std::byte*>(tap_) + i * 2, 2);
                tap_[i] = __half2float(value);
            }
    };
    try {
        std::memcpy(m.staging.data(), pixels, std::size_t(n) * P);
        CUDA_CHECK(cudaMemcpyAsync(bytes, m.staging.data(), std::size_t(n) * P, cudaMemcpyHostToDevice, s));
        mark("upload");
        CUDA_CHECK(cudaEventRecord(m.begin, s));
        // The patch product reads its FP32 rows from the activations' place and leaves its result behind them.
        auto *patches = reinterpret_cast<float*>(a), *embedded = patches + std::size_t(n) * P;
        patches_to_float(bytes, patches, std::size_t(n) * P, s);
        std::swap(g, embedded);
        product(patches, m.weight<float>("v.patch_embd.weight"), CUDA_R_32F, n, E, P);
        std::swap(g, embedded);
        embed_finish(embedded, x, m.weight<float>("v.patch_embd.bias"), m.weight<float>("v.position_embd.weight"), shape_.table, E, n,
                     columns, rows, s);
        rotary_table(rotary, n, columns, shape_.theta, s);
        mark("patches");
        tap(-1);
        for (int layer = 0; layer < shape_.layers; ++layer) {
            const auto name = "v.blk." + std::to_string(layer) + ".";
            const auto qkv = name + "attn_qkv", out = name + "attn_out", up = name + "ffn_up", down = name + "ffn_down";
            const auto rotated = quantized(qkv, E), projected = quantized(out, E);
            norm(name + "ln1", quantizes(qkv) ? &rotated : nullptr);
            mark("norm");
            const bool int8_scores = shape_.int8_scores && quantizes(qkv) && fused && n >= kInt8Scores;
            const std::size_t count = std::size_t(shape_.heads) * n;
            auto* scales = reinterpret_cast<float*>(base + at.head_scales);         // of Q's rows, K's heads and V's heads
            auto* levels = int8_scores ? scales + count + shape_.heads : nullptr;
            if (quantizes(qkv) && fused) fused_qkv(operands(qkv, rotated, n, 3 * E), rotary, q, k, v, levels, shape_.heads, s);
            else split_qkv(multiply(qkv, n, 3 * E, E, quantizes(qkv)), rotary, q, k, v, n, shape_.heads, s);
            mark("qkv");
            auto* attended = quantizes(out) ? heads_out : a;
            if (int8_scores) {
                auto* codes = reinterpret_cast<std::int8_t*>(base + at.head_codes);
                const HeadCodes qs{codes, scales}, ks{codes + count * kCodeRow, scales + count};
                quantize_queries(q, codes, scales, n, shape_.heads, s);
                mark("q_codes");
                quantize_keys(k, codes + count * kCodeRow, scales + count, n, shape_.heads, s);
                auto* packed = codes + count * kCodeRow + shape_.heads * key_bytes(n);
                mark("k_codes");
                quantize_values(v, packed, levels, n, shape_.heads, s);
                mark("v_codes");
                attention_int8(qs, ks, {packed, levels}, attended, n, shape_.heads, s);
            } else {
                attention(q, k, v, attended, n, shape_.heads, s);
            }
            mark("attention");
            if (quantizes(out)) quantize_rows(attended, projected, n, E, s);
            add(out, projected, E);
            mark("attn_out");
            const auto risen = quantized(up, E, fused), hidden = quantized(down, F, fused);
            norm(name + "ln2", quantizes(up) ? &risen : nullptr);
            mark("norm");
            if (quantizes(up) && fused) {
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
        layer_norm(x, m.weight<float>("v.post_ln.weight"), m.weight<float>("v.post_ln.bias"), first8 ? heads_out : a, n, E, shape_.eps, s);
        if (first8) quantize_rows(heads_out, first, merged, M, s);
        if (first8 && fused) {
            fused_gelu(operands("mm.0", first, merged, M), second8 ? heads_out : a, true, s);
            if (second8) quantize_rows(heads_out, second, merged, M, s);
        } else {
            const auto middle = multiply("mm.0", merged, M, M, first8);
            if (second8) quantize_gelu(middle, second, merged, M, s); else store_gelu(middle, a, merged, M, true, s);
        }
        if (second8 && fused) fused_store(operands("mm.2", second, merged, R), result, s);
        else store_product(multiply("mm.2", merged, R, M, second8), result, merged, R, s);
        mark("merger");
        CUDA_CHECK(cudaEventRecord(m.end, s));
        const std::size_t size = std::size_t(merged) * shape_.output * 2;
        CUDA_CHECK(cudaMemcpyAsync(m.staging.data(), result, size, cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        CUDA_CHECK(cudaGetLastError());
        std::memcpy(out, m.staging.data(), size);
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, m.begin, m.end));
        seconds_ = ms * 1e-3;
    } catch (...) {
        cudaStreamSynchronize(s);       // nothing of a failed image may still run when its memory is reused
        cudaGetLastError();
        throw;
    }
}

} // namespace shifter_native::vision
