#include "shifter/regions/shifter/qwen4_moe/sycl/qsa_index.h"

#include "shifter/kernels/sycl/common/bf16.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace shifter_native::models::qwen4_moe::sycl_backend {
namespace {

using ops::sycl_backend::bf16_bits;
using ops::sycl_backend::bf16_value;

float rounded(float value) {
    return bf16_value(bf16_bits(value));
}

}  // namespace

QsaIndex::QsaIndex(int width, int heads, int ratio, int budget, int rotary, float theta, float epsilon)
    : width_(width), heads_(heads), ratio_(ratio), budget_(budget), rotary_(rotary), theta_(theta),
      epsilon_(epsilon) {
    if (width <= 0 || heads <= 0 || ratio <= 0 || budget < ratio || budget % ratio ||
        rotary <= 0 || rotary > width || rotary % 2 || !std::isfinite(theta) || theta <= 0.0f ||
        !std::isfinite(epsilon) || epsilon <= 0.0f)
        throw std::invalid_argument("Invalid Qwen4 QSA index geometry");
    pending_.resize(std::size_t(ratio_) * width_);
}

void QsaIndex::normalize_rotate(std::span<std::uint16_t> row,
                                std::span<const std::uint16_t> gain, int position) const {
    float sum = 0.0f;
    for (const auto bits : row) {
        const float value = bf16_value(bits);
        sum = std::fma(value, value, sum);
    }
    const float inverse = 1.0f / std::sqrt(sum / float(width_) + epsilon_);
    for (int col = 0; col < width_; ++col)
        row[col] = bf16_bits(bf16_value(row[col]) * inverse * (1.0f + bf16_value(gain[col])));
    const int half = rotary_ / 2;
    for (int col = 0; col < half; ++col) {
        const float angle = float(position) * std::pow(theta_, -2.0f * float(col) / float(rotary_));
        const float cosine = rounded(std::cos(angle)), sine = rounded(std::sin(angle));
        const float a = bf16_value(row[col]), b = bf16_value(row[col + half]);
        row[col] = bf16_bits(rounded(a * cosine) - rounded(b * sine));
        row[col + half] = bf16_bits(rounded(b * cosine) + rounded(a * sine));
    }
}

void QsaIndex::absorb(int position, std::span<const std::uint16_t> pending, std::span<const std::uint16_t> new_blocks) {
    if (position < position_ || pending.size() != pending_.size() || new_blocks.size() % std::size_t(width_))
        throw std::invalid_argument("Invalid Qwen4 QSA index state");
    pooled_.insert(pooled_.end(), new_blocks.begin(), new_blocks.end());
    if (pooled_.size() != std::size_t(position / ratio_) * width_)
        throw std::invalid_argument("Inconsistent Qwen4 QSA index state");
    std::copy(pending.begin(), pending.end(), pending_.begin());
    position_ = position;
}

std::vector<int> QsaIndex::advance(std::span<const std::uint16_t> projected,
                                   std::span<const std::uint16_t> key_gain,
                                   std::span<const std::uint16_t> query_gain) {
    const auto width = std::size_t(width_);
    const auto query_size = width * heads_;
    if (projected.size() != query_size + width || key_gain.size() != width || query_gain.size() != width ||
        position_ == std::numeric_limits<int>::max())
        throw std::invalid_argument("Invalid Qwen4 QSA index row");

    const int position = position_++;
    const int visible = position + 1;
    const auto raw_key = projected.subspan(query_size);
    std::copy(raw_key.begin(), raw_key.end(), pending_.begin() + (position % ratio_) * width);
    const int completed = visible / ratio_;
    const int tail = visible % ratio_;
    if (tail == 0) {
        const auto start = pooled_.size();
        pooled_.resize(start + width);
        auto pooled = std::span(pooled_).subspan(start, width);
        for (int col = 0; col < width_; ++col) {
            float sum = 0.0f;
            for (int row = 0; row < ratio_; ++row) sum += bf16_value(pending_[row * width + col]);
            pooled[col] = bf16_bits(sum / float(ratio_));
        }
        normalize_rotate(pooled, key_gain, visible - ratio_);
    }

    const int keep = budget_ / ratio_;
    if (completed <= keep) return {};

    std::vector<std::uint16_t> queries(projected.begin(), projected.begin() + query_size);
    for (int head = 0; head < heads_; ++head)
        normalize_rotate(std::span(queries).subspan(head * width, width), query_gain, position);

    std::vector<float> scores(completed);
    std::vector<int> blocks(completed);
    std::iota(blocks.begin(), blocks.end(), 0);
    for (int block = 0; block < completed; ++block) {
        for (int head = 0; head < heads_; ++head) {
            float product = 0.0f;
            for (int col = 0; col < width_; ++col)
                product = std::fma(bf16_value(queries[head * width + col]),
                                   bf16_value(pooled_[block * width + col]), product);
            scores[block] += std::fmax(product, 0.0f);
        }
    }
    std::partial_sort(blocks.begin(), blocks.begin() + keep, blocks.end(),
        [&](int left, int right) {
            if (scores[left] == scores[right]) return left < right;
            return scores[left] > scores[right];
        });
    std::vector<int> selected;
    selected.reserve(std::size_t(budget_) + tail);
    for (int rank = 0; rank < keep; ++rank)
        for (int offset = 0; offset < ratio_; ++offset)
            selected.push_back(blocks[rank] * ratio_ + offset);
    for (int i = visible - tail; i < visible; ++i) selected.push_back(i);
    return selected;
}

}  // namespace shifter_native::models::qwen4_moe::sycl_backend
