#include "shifter/regions/shared/experts/parallel/decode_offload.h"
#include "shifter/recipes/shared/native/common/expert_worker.h"
#pragma once
#include "shifter/recipes/shared/native/common/cpu_decode.h"
#include "shifter/regions/shared/cuda/expert_notice_service.h"
#include <atomic>
#include <thread>

#include "shifter/recipes/shifter/qwen4_moe/native/load/weights.h"
#include "shifter/recipes/shared/native/common/parallel_expert_rows.h"
#include "shifter/regions/shared/cuda/expert_slots.h"
#include "shifter/regions/shared/experts/cpu/worker.h"
#include "shifter/regions/shared/experts/parallel/region.h"

#include "shifter/recipes/shared/native/common/expert_simd.h"
#include "shifter/recipes/shared/native/common/expert_team.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace shifter_native::models::qwen4_moe::cpu_miss {

inline float bf16(std::uint16_t x) {
    return std::bit_cast<float>(std::uint32_t(x) << 16);
}

inline float round_bf16(float x) {
    const auto bits = std::bit_cast<std::uint32_t>(x);
    return std::isfinite(x) ? bf16((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) : x;
}

// A pooled plane has no contiguous host copy: its experts are read through ExpertResidency::cpu_table. The device
// address stands in so `supports` sees a plane the CPU can serve.
inline const void* host_view(const BankField& field) {
    return field.tiered ? (field.tiered.host_backed() ? field.tiered.host_view() : field.tiered.data()) : field.host.data();
}

inline bool supports(const Bank& bank) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (!__builtin_cpu_supports("fma") || !__builtin_cpu_supports("avx2")) return false;
#else
    return false;
#endif
    using enum ops::PackedRowEncoding;
    const bool siq = bank.encoding == SIQ300 || bank.encoding == SIQ350 || bank.encoding == SIQ425;
    if (!siq && bank.encoding != SQ4) return false;
    return host_view(bank.fields.at(siq ? "fields" : "q")) &&
        (siq || host_view(bank.fields.at("r")));
}

struct MatrixMetadata {
    std::vector<std::uint16_t> scales;
    std::vector<std::int8_t> book, second, signs;
    std::vector<std::uint32_t> signed_book;
    expert_simd::Table table;

    void expand_book(int bits) {
        if ((bits==14 || bits==17) && !book.empty() &&
            table.init(bits, reinterpret_cast<const unsigned char*>(book.data()),
                       reinterpret_cast<const unsigned char*>(second.data()))) return;
        if (bits == 17 || book.empty() || std::find(book.begin(), book.end(), -128) != book.end()) return;
        signed_book.resize(1u << bits);
        for (unsigned i = 0; i < signed_book.size(); ++i) {
            const auto base = (i & ((1u << (bits - 4)) - 1)) * 4;
            unsigned word = 0;
            for (unsigned j = 0; j < 4; ++j) {
                const int v = book[base + j];
                word |= unsigned(std::uint8_t((i >> (bits - 4 + j)) & 1 ? -v : v)) << (8 * j);
            }
            signed_book[i] = word;
        }
    }

    void load(const Bank& bank, cudaStream_t stream) {
        const auto bits = int(bank.encoding);
        const auto packed = bank.packed_rows();
        const auto& field = bank.fields.at("co");
        scales.resize(bank.rows);
        if (const auto* source = static_cast<const std::uint16_t*>(host_view(field)))
            std::copy_n(source, scales.size(), scales.begin());
        else
            CUDA_CHECK(cudaMemcpyAsync(scales.data(), packed.scales, scales.size() * sizeof(scales[0]),
                                       cudaMemcpyDeviceToHost, stream));
        if (bits != 4) {
            if (bits == 17) {
                second.resize(1024);
                CUDA_CHECK(cudaMemcpyAsync(second.data(), packed.second_book, second.size(), cudaMemcpyDeviceToHost, stream));
            }
            book.resize(bits == 17 ? 512 : 1 << (bits - 2));
            CUDA_CHECK(cudaMemcpyAsync(book.data(), packed.first_book, book.size(), cudaMemcpyDeviceToHost, stream));
        }
        if (bank.rotation_signs) {
            signs.resize(bank.width);
            CUDA_CHECK(cudaMemcpyAsync(signs.data(), packed.signs, signs.size(), cudaMemcpyDeviceToHost, stream));
        }
    }
};

struct Callback {
    const Bank *gate{}, *down{};
    const MatrixMetadata *g{}, *d{};
    const cuda_slots::ExpertMissRequest* request{};
    TaskPool* pool{};
    float* result{};
    int experts{};
    std::exception_ptr* error{};
    shifter_native::experts::CpuExpertWorker* worker{};
    ExpertResidency* store{};   // the RAM-limited store: reads missed experts that have no RAM block
};

inline void compute(const Callback&, struct MissTiming*);

struct Workspace {
    shifter_native::experts::CpuExpertWorker worker;
    std::map<const Bank*, Callback> callbacks;
    std::exception_ptr failure;
    float* mapped_output{};
    cuda_slots::ExpertMissRequest* mapped_request{};
    std::map<const Bank*, MatrixMetadata> metadata;
    PinnedHostBuffer output;
    PinnedHostBuffer request{sizeof(cuda_slots::ExpertMissRequest)};
    std::unique_ptr<cuda_slots::ExpertNoticeService> service;
};

struct Matrix {
    const Bank& bank;
    int columns, rows, bits;
    const std::uint8_t* codes;
    const std::uint8_t* groups;
    const MatrixMetadata& metadata;
    // The RAM-limited store: per-expert addresses instead of one contiguous plane.
    ExpertResidency::HostTable code_table{}, group_table{};

    Matrix(const Bank& source, int experts, const MatrixMetadata& fields, const ExpertResidency* pool = nullptr)
        : bank(source), columns(bank.width), rows(bank.rows / experts), bits(int(bank.encoding)),
          codes(static_cast<const std::uint8_t*>(host_view(bank.fields.at(bits == 4 ? "q" : "fields")))),
          groups(bits == 4 ? static_cast<const std::uint8_t*>(host_view(bank.fields.at("r"))) : nullptr),
          metadata(fields) {
        if (pool) {
            code_table = pool->cpu_table(bank.fields.at(bits == 4 ? "q" : "fields"));
            if (bits == 4) group_table = pool->cpu_table(bank.fields.at("r"));
        }
    }

    // Bases such that `base + (expert * stride + offset)` addresses the expert's own bytes.
    const std::uint8_t* code_base(int expert) const {
        return code_table.entries ? code_table.entries[expert] - std::ptrdiff_t(expert) * code_table.stride : codes;
    }
    const std::uint8_t* group_base(int expert) const {
        return group_table.entries ? group_table.entries[expert] - std::ptrdiff_t(expert) * group_table.stride : groups;
    }

    bool wide() const {
        return columns % 512 == 0 && (bits == 4 || !metadata.table.words.empty());
    }

    void prepare(std::span<float> input) const {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (wide()) {
            expert_simd::rotate<false>(input.data(), columns, metadata.signs.empty() ? nullptr :
                reinterpret_cast<const unsigned char*>(metadata.signs.data()));
            return;
        }
#endif
        const auto& signs = metadata.signs;
        if (signs.empty()) return;
        for (std::size_t i = 0; i < input.size(); ++i) input[i] *= signs[i];
        for (std::size_t block = 0; block < input.size(); block += 512)
            for (int distance = 1; distance < 512; distance *= 2)
                for (int base = 0; base < 512; base += 2 * distance)
                    for (int j = 0; j < distance; ++j) {
                        auto& a = input[block + base + j];
                        auto& b = input[block + base + j + distance];
                        const auto first = a;
                        a = first + b;
                        b = first - b;
                    }
        for (auto& x : input) x *= 0.04419417382415922f;
    }

    void group(const std::uint8_t* codes, const std::uint8_t* groups, std::size_t row, int column, int (&out)[4]) const {
        const auto flat = bank.tile_columns
            ? (row & ~std::size_t(15)) * columns + (column / 128 * 128) * 16 + (row % 16) * 128 + column % 128
            : row * columns + column;
        if (bits == 4) {
            const unsigned word = codes[flat / 2] | (unsigned(codes[flat / 2 + 1]) << 8);
            const int state = (groups[flat / 16] >> (2 * ((flat / 4) % 4))) & 3;
            for (int k = 0; k < 4; ++k) {
                const int code = (int((word >> (4 * k)) & 15) ^ 8) - 8;
                out[k] = (2 * code + (state & 1)) * (1 << (state >> 1));
            }
        } else {
            const auto offset = flat / 4 * bits;
            const auto* cursor = codes + offset / 8;
            const int shift = offset % 8;
            unsigned word = cursor[0] | (unsigned(cursor[1]) << 8);
            if (shift + bits > 16) word |= unsigned(cursor[2]) << 16;
            const unsigned field = (word >> shift) & ((1u << bits) - 1);
            if (bits == 17) {
                for (int i = 0; i < 2; ++i) {
                    out[i] = metadata.book[(field & 255) * 2 + i];
                    out[i + 2] = metadata.second[(field >> 8) * 2 + i];
                }
                return;
            }
            const auto index = field & ((1u << (bits - 4)) - 1);
            for (int k = 0; k < 4; ++k)
                out[k] = (field & (1u << (bits - 4 + k)) ? -1 : 1) * metadata.book[index * 4 + k];
        }
    }

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    // Decode 16 adjacent values directly from the two compact pair tables.
    // Each half of a 32-column block occupies 68 bits. The two loads
    // overlap by one byte and never extend beyond the 17-byte block.
    __m128i pairs17(const std::uint8_t* p, unsigned shift) const {
        std::uint64_t v;
        std::memcpy(&v, p, sizeof(v));
        v >>= shift;
        const auto last = (v >> 51) | (std::uint32_t(p[8]) << (13 - shift));
        const auto decode = [&](unsigned field) {
            std::uint16_t low, high;
            std::memcpy(&low, metadata.book.data() + 2 * (field & 255), 2);
            std::memcpy(&high, metadata.second.data() + 2 * ((field >> 8) & 511), 2);
            return unsigned(low) | unsigned(high) << 16;
        };
        return _mm_setr_epi32(decode(v), decode(v >> 17), decode(v >> 34), decode(last));
    }

    template<int Bits>
    [[gnu::target("avx2,fma")]]
    float packed_dot(const std::uint8_t* codes, const std::uint8_t* groups, std::size_t row, const float* x) const {
        constexpr unsigned mask = (1u << Bits) - 1;
        const auto* table = metadata.signed_book.data();
        alignas(32) float warp[32];
        const auto tile = bank.tile_columns;
        const auto base = tile ? (row & ~std::size_t(15)) * columns + (row % 16) * 128 : row * columns;
        const auto step = (tile ? 16 : 1) * 256;
        for (int lane = 0; lane < 32; lane += 2) {
            auto accum = _mm_setzero_ps();
            auto flat = base + (tile ? (lane / 16 * 16 * 16 + lane % 16) : lane) * 8;
            for (int col = lane * 8; col < columns; col += 256, flat += step) {
                __m128i q;
                if constexpr (Bits == 17) {
                    q = pairs17(codes + flat / 4 * 17 / 8, (lane & 2) * 2);
                } else if constexpr (Bits == 4) {
                    const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes + flat/2));
                    const auto nibble = _mm_set1_epi8(15);
                    const auto packed = _mm_unpacklo_epi8(_mm_and_si128(bytes,nibble),
                        _mm_and_si128(_mm_srli_epi16(bytes,4),nibble));
                    const auto sign = _mm_set1_epi8(8);
                    const auto value = _mm_sub_epi8(_mm_xor_si128(packed,sign),sign);
                    const auto states = _mm_shuffle_epi8(_mm_srlv_epi32(_mm_set1_epi32(groups[flat/16]),
                        _mm_setr_epi32(0,2,4,6)), _mm_setr_epi32(0,0x04040404,0x08080808,0x0c0c0c0c));
                    const auto v = _mm_add_epi8(_mm_add_epi8(value,value),_mm_and_si128(states,_mm_set1_epi8(1)));
                    q = _mm_add_epi8(v,_mm_and_si128(v,_mm_cmpeq_epi8(_mm_and_si128(states,_mm_set1_epi8(2)),_mm_set1_epi8(2))));
                } else {
                    const auto* packed = codes + flat / 4 * Bits / 8;
                    std::uint32_t lo, hi;
                    std::memcpy(&lo, packed, 4);
                    std::memcpy(&hi, packed + Bits / 2 - 4, 4);
                    const auto word = std::uint64_t(lo) | (std::uint64_t(hi) << (Bits * 4 - 32));
                    q = _mm_setr_epi32(table[word & mask], table[(word >> Bits) & mask],
                        table[(word >> (2 * Bits)) & mask], table[(word >> (3 * Bits)) & mask]);
                }
                const auto pairs = _mm_shuffle_epi8(q, _mm_setr_epi8(0,1,8,9,2,3,10,11,4,5,12,13,6,7,14,15));
                auto a = _mm_loadu_ps(x + col), b = _mm_loadu_ps(x + col + 8);
                accum = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(pairs)), _mm_movelh_ps(a,b), accum);
                accum = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(pairs,4))), _mm_movehl_ps(b,a), accum);
                a = _mm_loadu_ps(x + col + 4);
                b = _mm_loadu_ps(x + col + 12);
                accum = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(pairs,8))), _mm_movelh_ps(a,b), accum);
                accum = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(pairs,12))), _mm_movehl_ps(b,a), accum);
            }
            _mm_storel_epi64(reinterpret_cast<__m128i*>(warp + lane), _mm_castps_si128(_mm_hadd_ps(accum, accum)));
        }
        for (int stride = 16; stride; stride /= 2)
            for (int i = 0; i < stride; ++i) warp[i] += warp[i + stride];
        return warp[0] * bf16(metadata.scales[row]);
    }

    [[gnu::target("avx2,fma")]]
#endif
    float dot(int expert, int row, std::span<const float> input) const {
        std::array<float, 32> warp;
        const auto row_index = std::size_t(expert) * rows + row;
        const auto* codes = code_base(expert);
        const auto* groups = group_base(expert);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (wide()) {
            const auto base = bank.tile_columns ? (row_index & ~std::size_t(15))*columns + row_index%16*128
                                                : row_index*columns;
            const auto* lut = metadata.table.words.data();
            const auto* src = codes + (bits == 4 ? base/2 : base/32*bits);
            const auto fast = [&]<bool Tile>() {
                if (bits == 17) return expert_simd::dot<17,false,Tile>(src,lut,input.data(),columns);
                if (bits == 14) return expert_simd::dot<14,false,Tile>(src,lut,input.data(),columns);
                return expert_simd::dot<4,false,Tile>(src,nullptr,input.data(),columns,groups+base/16);
            };
            const float value = bank.tile_columns ? fast.template operator()<true>() : fast.template operator()<false>();
            return value * bf16(metadata.scales[row_index]);
        }
        if (bits == 17) return packed_dot<17>(codes, groups, row_index, input.data());
        if (bits == 4) return packed_dot<4>(codes, groups, row_index, input.data());
        if (!metadata.signed_book.empty()) {
            if (bits == 12) return packed_dot<12>(codes, groups, row_index, input.data());
            if (bits == 14) return packed_dot<14>(codes, groups, row_index, input.data());
        }
        for (int lane = 0; lane < 32; lane += 2) {
            auto accumulator = _mm_setzero_ps();
            for (int column = lane * 8; column < columns; column += 256)
                for (int offset = 0; offset < 8; offset += 4) {
                    int a[4], b[4];
                    group(codes, groups, row_index, column + offset, a);
                    group(codes, groups, row_index, column + offset + 8, b);
                    const auto wa = _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a)));
                    const auto wb = _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b)));
                    const auto* x = input.data() + column + offset;
                    const auto xa = _mm_loadu_ps(x);
                    const auto xb = _mm_loadu_ps(x + 8);
                    // Each pair keeps the fused CUDA dot's even and odd accumulation order.
                    accumulator = _mm_fmadd_ps(_mm_movelh_ps(wa, wb), _mm_movelh_ps(xa, xb), accumulator);
                    accumulator = _mm_fmadd_ps(_mm_movehl_ps(wb, wa), _mm_movehl_ps(xb, xa), accumulator);
                }
            alignas(16) float partial[4];
            _mm_store_ps(partial, accumulator);
            warp[lane] = partial[0] + partial[1];
            warp[lane + 1] = partial[2] + partial[3];
        }
#else
        for (int lane = 0; lane < 32; ++lane) {
            float even = 0.f, odd = 0.f;
            for (int column = lane * 8; column < columns; column += 256)
                for (int offset = 0; offset < 8; offset += 4) {
                    int q[4];
                    group(codes, groups, row_index, column + offset, q);
                    const auto* x = input.data() + column + offset;
                    even = std::fma(float(q[0]), x[0], even);
                    odd = std::fma(float(q[1]), x[1], odd);
                    even = std::fma(float(q[2]), x[2], even);
                    odd = std::fma(float(q[3]), x[3], odd);
                }
            warp[lane] = even + odd;
        }
#endif
        for (int stride = 16; stride; stride /= 2)
            for (int lane = 0; lane < stride; ++lane) warp[lane] += warp[lane + stride];
        return warp[0] * bf16(metadata.scales[row_index]);
    }

};

inline Callback& prepare(const Bank& gate, const Bank& down, int experts, cudaStream_t readback,
                         TaskPool& pool, Workspace& workspace, ExpertResidency* store = nullptr) {
    if (auto it = workspace.callbacks.find(&gate); it != workspace.callbacks.end()) return it->second;
    const auto bytes = 8 * (down.rows / experts) * sizeof(float);
    if (!workspace.output.size()) {
        workspace.output = PinnedHostBuffer(bytes);
        void* mapped{};
        CUDA_CHECK(cudaHostGetDevicePointer(&mapped, workspace.output.data(), 0));
        workspace.mapped_output = static_cast<float*>(mapped);
        CUDA_CHECK(cudaHostGetDevicePointer(&mapped, workspace.request.data(), 0));
        workspace.mapped_request = static_cast<cuda_slots::ExpertMissRequest*>(mapped);
    }
    if (workspace.output.size() != bytes) throw std::logic_error("inconsistent CPU expert geometry");
    const auto [g, new_gate] = workspace.metadata.try_emplace(&gate);
    const auto [d, new_down] = workspace.metadata.try_emplace(&down);
    if (new_gate) g->second.load(gate, readback);
    if (new_down) d->second.load(down, readback);
    CUDA_CHECK(cudaStreamSynchronize(readback));
    if (new_gate) g->second.expand_book(int(gate.encoding));
    if (new_down) d->second.expand_book(int(down.encoding));
    return workspace.callbacks.emplace(&gate, Callback{&gate, &down, &g->second, &d->second,
        static_cast<const cuda_slots::ExpertMissRequest*>(workspace.request.data()), &pool,
        static_cast<float*>(workspace.output.data()), experts, &workspace.failure, &workspace.worker, store}).first->second;
}

// No CUDA calls from the callback. Its readback and the device join are
// stream ordered, so the single pinned request and result can be reused.
struct MissTiming {
    static long long now() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    long long begin{}, gate{}, rotate{}, down{};
};

// The CUDA artifact's expert rows (tiled columns, SIQ and grouped SQ4) through the shared CPU worker. The input
// rotation is one per bank, so the routes of the token share it; the activation and rounding follow the fused
// CUDA expert kernel, and the down rows are left unrounded for the device join.
struct CudaCodec {
    using Expert = int;
    static constexpr bool kBankRotation = true;
    const Matrix& gate;
    const Matrix& down_matrix;
    int experts;

    unsigned expert_count() const { return unsigned(experts); }
    unsigned columns() const { return unsigned(gate.columns); }
    unsigned hidden() const { return unsigned(down_matrix.columns); }
    Expert expert(unsigned id) const { return int(id); }
    std::span<const float> rotate_gate(Expert, std::span<const float> x, std::span<float> scratch) const {
        std::copy(x.begin(), x.end(), scratch.begin());
        gate.prepare(scratch);
        return scratch;
    }
    std::span<const float> rotate_up(Expert, std::span<const float>, std::span<const float> gate_input,
                                     std::span<float>) const { return gate_input; }
    void gate_up(Expert e, std::span<const float> input, std::span<const float>, std::span<float> hidden_rows,
                 std::span<float>, unsigned first) const {
        for (std::size_t r = 0; r < hidden_rows.size(); ++r) {
            const int row = int(first + r);
            const auto gate_value = round_bf16(gate.dot(e, row, input));
            const auto up_value = round_bf16(gate.dot(e, row + down_matrix.columns, input));
            const auto sigmoid = 1.f / (1.f + std::exp(-gate_value));
            hidden_rows[r] = round_bf16(round_bf16(gate_value * sigmoid) * up_value);
        }
    }
    std::span<const float> rotate_down(Expert, std::span<const float> hidden_rows, std::span<float> scratch) const {
        std::copy(hidden_rows.begin(), hidden_rows.end(), scratch.begin());
        down_matrix.prepare(scratch);
        return scratch;
    }
    void down(Expert e, std::span<const float> input, std::span<float> output, unsigned first) const {
        for (std::size_t r = 0; r < output.size(); ++r) output[r] = down_matrix.dot(e, int(first + r), input);
    }
};

inline void compute(const Callback& cb, MissTiming* timing = nullptr) {
    const auto& request = *cb.request;
    const auto misses = request.mask;
    if (!misses) return;
    if (cb.store) cb.store->prepare_cpu_experts(*cb.gate, *cb.down, cb.request->routes, cb.request->mask);
    const Matrix gate_matrix(*cb.gate, cb.experts, *cb.g, cb.store), down_matrix(*cb.down, cb.experts, *cb.d, cb.store);
    constexpr unsigned paths = sizeof(cuda_slots::ExpertMissRequest::routes) / sizeof(int);
    std::array<std::uint32_t, paths> route_experts{};
    for (unsigned path = 0; path < paths; ++path) route_experts[path] = std::uint32_t(request.routes[path]);
    std::array<float, sizeof(cuda_slots::ExpertMissRequest::activation) / sizeof(std::uint16_t)> x;
    std::transform(std::begin(request.activation), std::end(request.activation), x.begin(), bf16);
    using Stage = shifter_native::experts::CpuExpertWorker::Stage;
    shifter_native::experts::run_decode_worker(1, misses, misses, route_experts, paths, x.data(), cb.result,
        unsigned(down_matrix.rows), [&](const auto& work) {
            cb.worker->run(work, CudaCodec{gate_matrix, down_matrix, cb.experts}, 8, [&](Stage stage) {
                if (!timing) return;
                (stage == Stage::gate ? timing->gate : stage == Stage::rotate ? timing->rotate : timing->down) = MissTiming::now();
            }, cb.pool);
        });
}

inline void execute_notice(const cuda_slots::Notice& notice) {
    auto callback = *reinterpret_cast<const Callback*>(notice.job);
    callback.request = &notice.request;
    if (!callback.request->mask) throw std::logic_error("invalid CPU assignment");
    compute(callback, nullptr);
}

inline void CUDART_CB callback(void* data) noexcept {
    auto& cb = *static_cast<Callback*>(data);
    try { compute(cb); }
    catch (...) { *cb.error = std::current_exception(); }
}

} // namespace shifter_native::models::qwen4_moe::cpu_miss
