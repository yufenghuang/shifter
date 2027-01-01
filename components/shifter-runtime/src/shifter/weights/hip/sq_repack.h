// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace shifter_native::artifact {

struct DirectSqInputs {
    std::filesystem::path source;
    // Native object ID to code bytes per block and ordered GGUF extents
    // (file byte offset, count of 32-value blocks).
    using Extent = std::pair<std::uint64_t, std::size_t>;
    std::map<std::string, std::pair<unsigned, std::vector<Extent>>> objects;
    // Optional host sink for canonical bytes before execution can change their layout.
    std::function<void(const std::string&, std::size_t, std::span<const std::byte>)> write_canonical;
};

class DirectSqUnavailable : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

hipError_t split_sq_blocks(const std::byte* packed, std::byte* codes, std::byte* states,
                           std::size_t blocks, unsigned width, hipStream_t stream);

} // namespace shifter_native::artifact
