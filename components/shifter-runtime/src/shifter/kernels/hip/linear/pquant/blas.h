// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <hip/hip_runtime_api.h>
#include <cstddef>
#include <memory>

namespace shifter_native::ops::detail {

// Prepared numerical-library resources. Calls using one context are serialized
// by the owner, like its stream and projection workspace. No handle allocation
// occurs during graph capture or replay.
class PquantBlasContext {
  public:
    struct Impl;
    explicit PquantBlasContext(int device);
    ~PquantBlasContext();
    PquantBlasContext(const PquantBlasContext &) = delete;
    PquantBlasContext &operator=(const PquantBlasContext &) = delete;
    bool prepare_vocabulary_transpose(const unsigned char* codes, int rows, int columns,
                                      hipStream_t stream);
    void clear_vocabulary_transpose() noexcept;
    [[nodiscard]] std::size_t vocabulary_transpose_bytes() const noexcept;
  private:
    std::unique_ptr<Impl> impl_;
    friend class PquantBlasScope;
};

// Bind prepared handles for one synchronous host dispatch/capture. Restore the
// previous binding on exit so no thread keeps a borrowed model resource alive.
class PquantBlasScope {
  public:
    explicit PquantBlasScope(PquantBlasContext &);
    ~PquantBlasScope();
    PquantBlasScope(const PquantBlasScope &) = delete;
    PquantBlasScope &operator=(const PquantBlasScope &) = delete;
  private:
    PquantBlasContext::Impl *previous_;
};
signed char* pquant_vocabulary_transpose(const unsigned char* codes, int tokens);
} // namespace shifter_native::ops::detail
