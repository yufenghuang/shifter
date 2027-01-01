#include "shifter/kernels/hip/block_drafter/draft_head.h"

#include "shifter/kernels/hip/pass/drafter.h"
#include "shifter/native/host/proposal_tail.h"
#include "shifter/recipes/types/hip/native/core/buffer.h"
#include "shifter/recipes/types/hip/native/core/chain.h"
#include "shifter/recipes/types/hip/native/core/device.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace shifter_native::ops {

struct DraftHead::Impl {
    BlockDrafterSetup s;                        // the head's fields only
    int sequences = 1;
    std::vector<bool> known;                    // tokens of the base vocabulary
    std::vector<host::ProposalTail> tails;
    DeviceBuffer memory;
    PinnedHostBuffer listed;                    // [sequences][kContext]: the context tokens, which the card reads in place
    pass::HeadBuffers q{};

    static std::size_t layout(pass::HeadBuffers& q, std::byte* memory, std::size_t base_rows, int sequences) {
        std::size_t at = 0;
        const auto take = [&](auto*& pointer, std::size_t bytes) {
            pointer = reinterpret_cast<std::remove_reference_t<decltype(pointer)>>(memory + at);
            at = (at + bytes + 255) / 256 * 256;
        };
        const auto rows_of = [&](pass::DraftRows& to, std::size_t rows) {
            take(to.planes, rows * pass::kDraftProxyRow);
            take(to.gains, rows * sizeof(float));
            take(to.ids, rows * sizeof(std::int32_t));
        };
        const std::size_t rows = (std::size_t(sequences) + 15) / 16 * 16;
        q.base_rows = int(base_rows);
        rows_of(q.base, base_rows);
        rows_of(q.own, std::size_t(sequences) * kContext);
        take(q.hidden, rows * 2048 * 2);
        take(q.scores, rows * (base_rows + kContext) * 2);
        std::byte* operand;
        take(operand, rows * 2048);
        q.operand = operand;
        take(q.operand_scales, rows * sizeof(float));
        take(q.refined, 2 * sizeof(float));
        take(q.parts, rows * pass::kDraftChunks * pass::kDraftWide * sizeof(unsigned long long));
        return at;
    }
};

std::size_t DraftHead::required_bytes(std::size_t base_rows, int sequences) {
    pass::HeadBuffers plan{};
    return Impl::layout(plan, nullptr, base_rows, sequences);
}

DraftHead::DraftHead(const DraftHeadSetup& setup) : impl_(std::make_unique<Impl>()) {
    static_assert(kContext == pass::kDraftContext && kMostRows == pass::kHeadRows);
    auto& m = *impl_;
    if (!setup.head.codes || setup.head.tile_columns != kHeadPlanes || (setup.encoding != PackedRowEncoding::SQ6 && setup.encoding != PackedRowEncoding::SQ8) ||
        setup.ids.empty() || setup.ids.size() % 16 || setup.sequences < 1 || setup.sequences > kMostRows)
        throw std::invalid_argument("invalid draft head setup");
    std::vector<std::int32_t> ids(setup.ids.begin(), setup.ids.end());
    std::sort(ids.begin(), ids.end());          // equal scores go to the lower token
    if (ids.front() < 0 || ids.back() >= setup.vocabulary || std::adjacent_find(ids.begin(), ids.end()) != ids.end())
        throw std::invalid_argument("the draft head's base vocabulary has missing or repeated tokens");
    m.s.head = setup.head;
    m.s.head_encoding = setup.encoding;
    m.s.head_rows = setup.vocabulary;
    m.s.device = setup.device;
    m.sequences = setup.sequences;
    m.known.resize(setup.vocabulary);
    for (int id : ids) m.known[id] = true;
    m.tails.assign(setup.sequences, host::ProposalTail(kContext));
    m.memory = DeviceBuffer(Device::cuda(setup.device), required_bytes(ids.size(), setup.sequences));
    Impl::layout(m.q, static_cast<std::byte*>(m.memory.data()), ids.size(), setup.sequences);
    const int own = setup.sequences * kContext;
    m.listed = PinnedHostBuffer(std::size_t(own) * sizeof(std::int32_t));
    std::fill_n(static_cast<std::int32_t*>(m.listed.data()), own, -1);
    PinnedHostBuffer list(ids.size() * sizeof(std::int32_t));
    std::memcpy(list.data(), ids.data(), list.size());
    hipStream_t stream;
    CUDA_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    CUDA_CHECK(pass::pack_rows(m.s, static_cast<const std::int32_t*>(list.data()), m.q.base, m.q.base_rows, false, stream));
    CUDA_CHECK(pass::pack_rows(m.s, static_cast<const std::int32_t*>(m.listed.data()), m.q.own, own, false, stream));
    CUDA_CHECK(hipStreamSynchronize(stream));
    CUDA_CHECK(hipStreamDestroy(stream));
}
DraftHead::~DraftHead() = default;

int DraftHead::rows() const { return impl_->q.base_rows; }
std::size_t DraftHead::device_bytes() const { return impl_->memory.size(); }
void DraftHead::reset(int sequence) { impl_->tails.at(sequence).reset(); }

void DraftHead::refresh(int sequence, std::span<const int> history, int pending, hipStream_t stream) {
    auto& m = *impl_;
    auto& tail = m.tails.at(sequence);
    if (!tail.refresh(history, pending, m.known)) return;
    // The previous list was read before the draft that the caller has waited for.
    const std::size_t at = std::size_t(sequence) * kContext;
    auto* listed = static_cast<std::int32_t*>(m.listed.data()) + at;
    std::memcpy(listed, tail.table().data(), kContext * sizeof(std::int32_t));
    const pass::DraftRows own{m.q.own.planes + at * pass::kDraftProxyRow, m.q.own.gains + at, m.q.own.ids + at};
    CUDA_CHECK(pass::pack_rows(m.s, listed, own, kContext, true, stream));
}

void DraftHead::propose(const void* hidden, std::span<const int> sequences, std::int32_t* winners, float* share, hipStream_t stream) const {
    const auto& m = *impl_;
    if (sequences.empty() || int(sequences.size()) > m.sequences || std::ranges::any_of(sequences, [&](int s) { return s < 0 || s >= m.sequences; }))
        throw std::invalid_argument("invalid rows of a draft head");
    pass::RowSequences of{};
    std::ranges::copy(sequences, of.of);
    const pdl::chain::Scope chain(stream);
    CUDA_CHECK(pass::best_tokens(m.s, m.q, static_cast<const std::uint16_t*>(hidden), of, int(sequences.size()), winners, share, stream));
}

} // namespace shifter_native::ops
