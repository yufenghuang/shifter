// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shifter/recipes/types/hip/native/core/quant_library.h"
#include "shifter/recipes/types/hip/native/core/buffer.h"
#include "shifter/recipes/types/hip/native/core/tensor.h"
#include "shifter/native/hip_include/shifter_native/ops/linear.h"
#include <memory>
#include <span>
namespace shifter_native::ops::library {
struct Plan;
// A model owns every plan and one shared scratch allocation. All calls use the
// model execution stream; no resources are allocated during graph replay.
class Owner {
public:
    Owner(Device device, int max_tokens);
    ~Owner();
    Owner(const Owner&)=delete;
    void prepare(Weight&, LinearPolicy, int max_columns);
    void finalize();
    size_t resident_bytes() const;
    size_t workspace_bytes() const;
    Device device;
    int max_tokens;
    DeviceBuffer scratch, output, rotated_input;
private:
    std::vector<std::unique_ptr<Plan>> plans;
    size_t scratch_bytes=0, output_bytes=0, rotated_input_bytes=0, resident=0;
    bool finalized=false;
};
// Scoped only around model preparation; execution never accesses thread-local
// state. Nested scopes restore their previous owner, including on exceptions.
class Preparation {
public:
    explicit Preparation(Owner&);
    ~Preparation();
    Preparation(const Preparation&)=delete;
private: Owner* previous;
};
void prepare(Weight&, LinearPolicy, int max_columns);
void validate(const Weight&);
void execute(const Tensor&, const Weight&, std::span<const Tensor>, LinearPolicy,
             hipStream_t, int epilogue=0, float clamp=0, int row_origin=-1);
}
