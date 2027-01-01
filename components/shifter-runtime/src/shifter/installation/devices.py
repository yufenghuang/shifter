"""Read CUDA device capabilities through the driver without creating a context."""
from __future__ import annotations
import ctypes as C

from shifter.host.drivers import load_driver


def cuda_devices():
    """Return device facts; absence of CUDA is normal for other engine backends."""
    try:
        return _query_cuda(load_driver('cuda'))
    except (OSError, AttributeError, RuntimeError):
        return ()


def _query_cuda(driver):
    signatures = {
        'cuInit': [C.c_uint],
        'cuDeviceGetCount': [C.POINTER(C.c_int)],
        'cuDeviceGet': [C.POINTER(C.c_int), C.c_int],
        'cuDeviceGetName': [C.c_char_p, C.c_int, C.c_int],
        'cuDeviceGetAttribute': [C.POINTER(C.c_int), C.c_int, C.c_int],
    }
    for name, args in signatures.items():
        fn = getattr(driver, name)
        fn.argtypes = args
        fn.restype = C.c_int

    def call(name, *args):
        status = getattr(driver, name)(*args)
        if status:
            raise RuntimeError(f'{name} returned {status}')

    call('cuInit', 0)
    count = C.c_int()
    call('cuDeviceGetCount', C.byref(count))
    result = []
    for ordinal in range(count.value):
        device, major, minor = C.c_int(), C.c_int(), C.c_int()
        name = C.create_string_buffer(256)
        call('cuDeviceGet', C.byref(device), ordinal)
        call('cuDeviceGetName', name, len(name), device.value)
        call('cuDeviceGetAttribute', C.byref(major), 75, device.value)
        call('cuDeviceGetAttribute', C.byref(minor), 76, device.value)
        result.append({'backend': 'cuda', 'device': ordinal,
                       'name': name.value.decode('utf-8', errors='replace'),
                       'compute_capability': [major.value, minor.value]})
    return tuple(result)
