"""List GPUs through each driver API without building anything or allocating device memory."""
from __future__ import annotations

import ctypes as C
import ctypes.util
import os
from dataclasses import replace
from pathlib import Path
from uuid import UUID

from shifter.host.drivers import load_driver
from shifter.runtime.devices import ApiView, pci_address


def _load(name, soname):
    return C.CDLL(ctypes.util.find_library(name) or soname)


def _check(status, what):
    if status:
        raise RuntimeError(f"{what} returned {status}")


def _text(buffer) -> str:
    return bytes(buffer).split(b"\0", 1)[0].decode("utf-8", errors="replace")


# --- CUDA and HIP ---------------------------------------------------------

class _NvmlMemory(C.Structure):
    _fields_ = [("total", C.c_ulonglong), ("free", C.c_ulonglong), ("used", C.c_ulonglong)]


def _nvml_free(uuids):
    """UUID -> free bytes of NVIDIA cards, from the driver's management library: CUDA itself needs a context to tell."""
    try:
        nvml = load_driver("nvml")
        _check(nvml.nvmlInit_v2(), "nvmlInit")
    except (OSError, AttributeError, RuntimeError):
        return {}
    free = {}
    for uuid in uuids:
        device, memory = C.c_void_p(), _NvmlMemory()
        name = f"GPU-{UUID(uuid)}".encode()
        if nvml.nvmlDeviceGetHandleByUUID(name, C.byref(device)) == 0 and nvml.nvmlDeviceGetMemoryInfo(device, C.byref(memory)) == 0:
            free[uuid] = memory.free
    nvml.nvmlShutdown()
    return free


def _amdgpu_free(pci, devices=Path("/sys/bus/pci/devices")):
    """Free bytes of an AMD card as its Linux driver counts them, or None."""
    try:
        total, used = (int((devices / pci / f"mem_info_vram_{name}").read_text()) for name in ("total", "used"))
    except (OSError, ValueError):
        return None
    return max(0, total - used)


def cuda_views():
    driver = load_driver("cuda")
    _check(driver.cuInit(0), "cuInit")
    count = C.c_int()
    _check(driver.cuDeviceGetCount(C.byref(count)), "cuDeviceGetCount")
    version = C.c_int()
    _check(driver.cuDriverGetVersion(C.byref(version)), "cuDriverGetVersion")
    views = []
    for ordinal in range(count.value):
        device = C.c_int()
        _check(driver.cuDeviceGet(C.byref(device), ordinal), "cuDeviceGet")

        def attribute(code):
            value = C.c_int()
            _check(driver.cuDeviceGetAttribute(C.byref(value), code, device), f"cuDeviceGetAttribute({code})")
            return value.value

        name, bus, uuid, total = C.create_string_buffer(256), C.create_string_buffer(32), \
            (C.c_ubyte * 16)(), C.c_size_t()
        _check(driver.cuDeviceGetName(name, len(name), device), "cuDeviceGetName")
        _check(driver.cuDeviceGetPCIBusId(bus, len(bus), device), "cuDeviceGetPCIBusId")
        _check(driver.cuDeviceGetUuid_v2(uuid, device), "cuDeviceGetUuid_v2")
        _check(driver.cuDeviceTotalMem_v2(C.byref(total), device), "cuDeviceTotalMem_v2")
        features = {name for name, code in (("host_map", 19), ("host_register", 99)) if attribute(code)}
        views.append(ApiView(
            "cuda", ordinal, _text(name.raw), pci=_text(bus.raw), uuid=bytes(uuid).hex(), vendor_id=0x10DE,
            kind="integrated" if attribute(18) else "discrete",
            total_bytes=total.value, driver=f"cuda {version.value}", features=features,
            limits={"compute_capability": (attribute(75), attribute(76)), "async_engines": attribute(40)}))
    free = _nvml_free([view.uuid for view in views])
    return [replace(view, free_bytes=free.get(view.uuid)) for view in views]


def hip_views():
    from shifter.installation.hip import configure_runtime

    configure_runtime()         # this is the first HIP call of the process
    hip = load_driver("hip")
    _check(hip.hipInit(0), "hipInit")
    count = C.c_int()
    _check(hip.hipGetDeviceCount(C.byref(count)), "hipGetDeviceCount")
    views = []
    for ordinal in range(count.value):
        name, bus, total = C.create_string_buffer(256), C.create_string_buffer(32), C.c_size_t()
        uuid = (C.c_ubyte * 16)()                       # 16 digits of the card's serial number, as text
        _check(hip.hipDeviceGetName(name, len(name), ordinal), "hipDeviceGetName")
        _check(hip.hipDeviceGetPCIBusId(bus, len(bus), ordinal), "hipDeviceGetPCIBusId")
        _check(hip.hipDeviceTotalMem(C.byref(total), ordinal), "hipDeviceTotalMem")
        known = hip.hipDeviceGetUuid(uuid, ordinal) == 0 and any(uuid)
        views.append(ApiView("hip", ordinal, _text(name.raw) or "AMD GPU", pci=_text(bus.raw), vendor_id=0x1002,
                             uuid=bytes(uuid).hex() if known else None,
                             total_bytes=total.value, free_bytes=_amdgpu_free(pci_address(_text(bus.raw)))))
    return views


# --- Level Zero -----------------------------------------------------------

class _ZeProperties(C.Structure):
    _fields_ = [("stype", C.c_uint32), ("pNext", C.c_void_p), ("type", C.c_uint32), ("vendorId", C.c_uint32),
                ("deviceId", C.c_uint32), ("flags", C.c_uint32), ("subdeviceId", C.c_uint32),
                ("coreClockRate", C.c_uint32), ("maxMemAllocSize", C.c_uint64),
                ("maxHardwareContexts", C.c_uint32), ("maxCommandQueuePriority", C.c_uint32),
                ("threadsPerEu", C.c_uint32), ("simdWidth", C.c_uint32), ("eusPerSubslice", C.c_uint32),
                ("subslicesPerSlice", C.c_uint32), ("slices", C.c_uint32), ("timerResolution", C.c_uint64),
                ("timestampBits", C.c_uint32), ("kernelTimestampBits", C.c_uint32), ("uuid", C.c_ubyte * 16),
                ("name", C.c_char * 256)]


class _ZePci(C.Structure):
    _fields_ = [("stype", C.c_uint32), ("pNext", C.c_void_p), ("domain", C.c_uint32), ("bus", C.c_uint32),
                ("device", C.c_uint32), ("function", C.c_uint32), ("genVersion", C.c_int32),
                ("width", C.c_int32), ("maxBandwidth", C.c_int64)]


class _ZeMemory(C.Structure):
    _fields_ = [("stype", C.c_uint32), ("pNext", C.c_void_p), ("flags", C.c_uint32),
                ("maxClockRate", C.c_uint32), ("maxBusWidth", C.c_uint32), ("totalSize", C.c_uint64),
                ("name", C.c_char * 256)]


# The Level Zero driver reads its environment once, at its first use in the process, and otherwise keeps freed device
# memory (about 3 GB on a 32 GB card) in a cache that no grant can see. Whoever uses the driver first must set these.
LEVEL_ZERO_ENV = {"NEOReadDebugKeys": "1", "ExperimentalEnableDeviceAllocationCache": "0"}


def prepare_level_zero():
    for key, value in LEVEL_ZERO_ENV.items():
        os.environ.setdefault(key, value)


class _ZesPci(C.Structure):
    _fields_ = [("stype", C.c_uint32), ("pNext", C.c_void_p), ("domain", C.c_uint32), ("bus", C.c_uint32),
                ("device", C.c_uint32), ("function", C.c_uint32), ("generation", C.c_int32), ("width", C.c_int32),
                ("maxBandwidth", C.c_int64), ("haveCounters", C.c_uint8 * 3)]


class _ZesMemory(C.Structure):
    _fields_ = [("stype", C.c_uint32), ("pNext", C.c_void_p), ("type", C.c_uint32), ("onSubdevice", C.c_uint8),
                ("subdeviceId", C.c_uint32), ("location", C.c_uint32), ("physicalSize", C.c_uint64),
                ("busWidth", C.c_int32), ("numChannels", C.c_int32)]


class _ZesMemoryState(C.Structure):
    _fields_ = [("stype", C.c_uint32), ("pNext", C.c_void_p), ("health", C.c_uint32), ("free", C.c_uint64),
                ("size", C.c_uint64)]


def level_zero_used_bytes():
    """{PCI address: device memory in use, whoever uses it}, by zesMemoryGetState of the Sysman API. It only reads, and needs no
    privilege and no ZES_ENABLE_SYSMAN. A device that does not tell is left out. Its own free size counts memory that the driver
    keeps for itself (0.6 GiB on a B70), so what can be allocated is the total of zeDeviceGetMemoryProperties less this."""
    prepare_level_zero()
    ze = load_driver("level_zero")
    if not hasattr(ze, "zesInit") or ze.zesInit(0):
        return {}

    def handles(function, *owner):
        count = C.c_uint32()
        if function(*owner, C.byref(count), None):
            return []
        found = (C.c_void_p * count.value)()
        return [] if function(*owner, C.byref(count), found) else [C.c_void_p(raw) for raw in found[:count.value]]

    used = {}
    for driver in handles(ze.zesDriverGet):
        for device in handles(ze.zesDeviceGet, driver):
            pci, total = _ZesPci(2), None
            if ze.zesDevicePciGetProperties(device, C.byref(pci)):
                continue
            for module in handles(ze.zesDeviceEnumMemoryModules, device):
                properties, state = _ZesMemory(0xb), _ZesMemoryState(0x1e)
                if ze.zesMemoryGetProperties(module, C.byref(properties)) or properties.location != 1 or \
                        ze.zesMemoryGetState(module, C.byref(state)):          # 1: on the device, not system memory
                    continue
                total = (total or 0) + state.size - state.free
            if total is not None:
                used[f"{pci.domain:04x}:{pci.bus:02x}:{pci.device:02x}.{pci.function:x}"] = total
    return used


def level_zero_views():
    used = level_zero_used_bytes()
    prepare_level_zero()
    ze = load_driver("level_zero")
    _check(ze.zeInit(0), "zeInit")
    count = C.c_uint32()
    _check(ze.zeDriverGet(C.byref(count), None), "zeDriverGet")
    drivers = (C.c_void_p * count.value)()
    _check(ze.zeDriverGet(C.byref(count), drivers), "zeDriverGet")
    views = []
    for driver in drivers:
        handle = C.c_void_p(driver)
        devices_count = C.c_uint32()
        _check(ze.zeDeviceGet(handle, C.byref(devices_count), None), "zeDeviceGet")
        devices = (C.c_void_p * devices_count.value)()
        _check(ze.zeDeviceGet(handle, C.byref(devices_count), devices), "zeDeviceGet")
        for raw in devices:
            device = C.c_void_p(raw)
            properties, pci = _ZeProperties(3), _ZePci(0x10008)
            _check(ze.zeDeviceGetProperties(device, C.byref(properties)), "zeDeviceGetProperties")
            if properties.type != 1:   # GPU
                continue
            has_pci = not ze.zeDevicePciGetPropertiesExt(device, C.byref(pci))
            memories = C.c_uint32()
            _check(ze.zeDeviceGetMemoryProperties(device, C.byref(memories), None), "zeDeviceGetMemoryProperties")
            heaps = (_ZeMemory * memories.value)(*[_ZeMemory(7) for _ in range(memories.value)])
            _check(ze.zeDeviceGetMemoryProperties(device, C.byref(memories), heaps), "zeDeviceGetMemoryProperties")
            address = f"{pci.domain:04x}:{pci.bus:02x}:{pci.device:02x}.{pci.function:x}" if has_pci else None
            total = sum(heap.totalSize for heap in heaps) or None
            views.append(ApiView(
                "level_zero", len(views), properties.name.decode("utf-8", errors="replace"), pci=address,
                uuid=bytes(properties.uuid).hex(), vendor_id=properties.vendorId, device_id=properties.deviceId,
                kind="integrated" if properties.flags & 1 else "discrete",
                total_bytes=total,
                free_bytes=max(0, total - used[address]) if total and address in used else None))
    return views


PROBES = {"cuda": cuda_views, "hip": hip_views, "level_zero": level_zero_views}
