#pragma once

#include "shifter/regions/shared/experts/parallel/host_rows.h"

#include <memory>
#include <pybind11/pybind11.h>

namespace shifter_native::experts {

inline constexpr char kHostExpertRowsCapsule[] = "shifter.HostExpertRows.v1";

inline pybind11::capsule export_host_expert_rows(std::shared_ptr<HostExpertRows> rows) {
    using Storage = std::shared_ptr<HostExpertRows>;
    auto pointer = std::make_unique<Storage>(std::move(rows));
    pybind11::capsule capsule(pointer.get(), kHostExpertRowsCapsule,
        [](void* value) { delete static_cast<Storage*>(value); });
    pointer.release();
    return capsule;
}

inline std::shared_ptr<HostExpertRows> bind_host_expert_rows(const pybind11::object& value) {
    if (value.is_none()) return {};
    if (!PyCapsule_IsValid(value.ptr(), kHostExpertRowsCapsule))
        throw pybind11::type_error("invalid shared expert result storage");
    return *static_cast<const std::shared_ptr<HostExpertRows>*>(PyCapsule_GetPointer(value.ptr(), kHostExpertRowsCapsule));
}

} // namespace shifter_native::experts
