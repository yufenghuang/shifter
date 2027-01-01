"""The GPU vendors' driver libraries, by the names each system gives them."""
import ctypes
import ctypes.util
import os
from pathlib import Path

# The ROCm runtime of a release wheel. It comes before any other: the compiled backend loads it too, and a process has one HIP runtime.
_PACKAGED_HIP = Path(__file__).parents[1] / "_rocm/lib/libamdhip64.so.7"

# library -> (name for the system's search, file names on Linux, file names on Windows)
_LIBRARIES = {
    "cuda": ("cuda", ("libcuda.so.1",), ("nvcuda.dll",)),
    "nvml": ("nvidia-ml", ("libnvidia-ml.so.1",), ("nvml.dll",)),
    "hip": ("amdhip64", ("libamdhip64.so", "/opt/rocm/lib/libamdhip64.so"), ("amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll")),
    "level_zero": ("ze_loader", ("libze_loader.so.1",), ("ze_loader.dll",)),
}


def candidates(library, windows=os.name == "nt"):
    search, linux, dlls = _LIBRARIES[library]
    if library == "hip" and not windows and _PACKAGED_HIP.is_file():
        return (str(_PACKAGED_HIP),)
    found = None if windows else ctypes.util.find_library(search)
    return ((found,) if found else ()) + (dlls if windows else linux)


def load_driver(library):
    """The driver library as a `ctypes.CDLL`. An OSError names what was looked for."""
    names, first = candidates(library), None
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError as error:
            first = first or error
    raise OSError(f"no {library} driver library ({', '.join(names)}): {first}")
