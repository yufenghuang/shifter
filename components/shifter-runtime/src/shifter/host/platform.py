"""Facts about the host system, independent of any device."""

import ctypes
import platform
from pathlib import Path

_PROCESSORS = {"amd64": "x86_64", "arm64": "aarch64"}


def matches_host(requirements, host=None):
    if host is None:
        host = {"system": platform.system(), "processor": platform.machine()}
    for field in ("system", "processor"):
        wanted = str(requirements.get(field, "")).lower()
        actual = str(host.get(field, "")).lower()
        if field == "processor":
            wanted = _PROCESSORS.get(wanted, wanted)
            actual = _PROCESSORS.get(actual, actual)
        if wanted and wanted != actual:
            return False
    return True


class _MemoryStatus(ctypes.Structure):          # Windows MEMORYSTATUSEX
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
        (name, ctypes.c_uint64) for name in ("total", "available", "page_total", "page_available", "virtual_total",
                                             "virtual_available", "extended_available")]


def available_memory():
    """RAM that programs can still take, in bytes, with what the system can drop from its file cache."""
    if platform.system() == "Windows":
        status = _MemoryStatus(length=ctypes.sizeof(_MemoryStatus))
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("the system does not tell its available memory")
        return status.available
    lines = Path("/proc/meminfo").read_text().splitlines()
    free = next(int(line.split()[1]) << 10 for line in lines if line.startswith("MemAvailable:"))
    return min(free, _group_memory(Path("/sys/fs/cgroup")))


def _group_memory(group):
    """What a container's limit leaves, with the file cache that counts against it; infinite without a limit."""
    try:
        limit, used = (group / "memory.max").read_text().strip(), int((group / "memory.current").read_text())
        cached = next(int(line.split()[1]) for line in (group / "memory.stat").read_text().splitlines() if line.startswith("inactive_file "))
    except (OSError, ValueError, StopIteration):
        return float("inf")
    return float("inf") if limit == "max" else max(0, int(limit) - used + cached)
