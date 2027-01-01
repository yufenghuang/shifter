"""Identify one physical device across the runtimes."""

import ctypes
from dataclasses import dataclass
from functools import cache
from uuid import UUID

from shifter.host.drivers import load_driver


def normalize_uuid(value):
    """The 32-digit lowercase form both runtimes can be compared in."""
    return UUID(str(value)).hex


@cache
def cuda_device_uuids():
    """UUIDs of the CUDA devices in ordinal order (driver API, no CUDA context is created)."""
    library = load_driver("cuda")
    if library.cuInit(0):
        raise RuntimeError("the CUDA driver did not initialize")
    count = ctypes.c_int()
    if library.cuDeviceGetCount(ctypes.byref(count)):
        raise RuntimeError("unable to count CUDA devices")
    uuids = []
    for ordinal in range(count.value):
        device = ctypes.c_int()
        raw = (ctypes.c_ubyte * 16)()
        if library.cuDeviceGet(ctypes.byref(device), ordinal) or library.cuDeviceGetUuid(raw, device):
            raise RuntimeError(f"unable to read the UUID of CUDA device {ordinal}")
        uuids.append(bytes(raw).hex())
    return tuple(uuids)


@dataclass(frozen=True)
class PhysicalDevice:
    """One GPU, named once. The CUDA ordinal and the UUID refer to the same silicon."""

    uuid: str
    cuda_ordinal: int | None = None


def resolve_physical_device(device=0, device_uuid=None, *, uuids=None):
    """Bind the profile's CUDA ordinal and optional UUID to one device, or refuse a mismatch."""
    uuids = cuda_device_uuids() if uuids is None else tuple(uuids)
    if not 0 <= device < len(uuids):
        raise ValueError(f"CUDA device {device} does not exist")
    actual = uuids[device]
    if device_uuid is not None and normalize_uuid(device_uuid) != actual:
        raise ValueError(f"device_uuid does not name CUDA device {device}")
    return PhysicalDevice(actual, device)
