"""Native endpoints. CUDA and HIP go through their driver libraries; SYCL through a small
compiled module (``shifter._transfer_sycl``)."""
from __future__ import annotations

import ctypes as C
from collections import deque
from contextlib import contextmanager
from functools import wraps
from importlib import import_module

from shifter.host.drivers import load_driver

from .transfer import Endpoint, TransferError


class _Driver:
    """The copy and event calls CUDA and HIP share, under their own names."""

    def __init__(self, library, prefix, names):
        self.library, self.prefix, self.names = library, prefix, names

    def __call__(self, key, *args):
        function = getattr(self.library, self.names.get(key, self.prefix + key))
        status = function(*args)
        if status:
            raise TransferError(f"{function.__name__} returned {status}")

    def status(self, key, *args) -> int:
        return getattr(self.library, self.names.get(key, self.prefix + key))(*args)


def _scoped(method):
    """Run a method with the endpoint's device current, then restore the caller's."""
    @wraps(method)
    def call(self, *args):
        with self._scope():
            return method(self, *args)
    return call


class _EventEndpoint(Endpoint):
    """One stream; one event per submitted ticket, recycled once observed complete."""

    ready, not_ready = 0, 600
    event_flags: tuple = ()

    def __init__(self, name, driver):
        super().__init__(name)
        self._driver = driver
        self._events: deque = deque()      # (ticket, event)
        self._spare: list = []
        self._stream = C.c_void_p()
        with self._scope():
            driver("StreamCreate", C.byref(self._stream), 1)

    def _scope(self):
        raise NotImplementedError

    @_scoped
    def _signal(self, ticket):
        event = self._spare.pop() if self._spare else C.c_void_p()
        if not event:
            self._driver("EventCreate", C.byref(event), *self.event_flags)
        self._driver("EventRecord", event, self._stream)
        self._events.append((ticket, event))

    # A driver registers a host range once per process, for all of its devices. Endpoints of the
    # same API share that registration and the last one to leave removes it.
    @_scoped
    def _register(self, host):
        if (shared := host.registrations.get(self.api)) is None:
            if self._driver.status(self.register_call, host.address, host.size, 1):    # portable
                return None
            shared = host.registrations[self.api] = [0, self._undo_registration(host.address)]
        shared[0] += 1
        return True

    def _undo_registration(self, address):
        def undo():
            with self._scope():
                self._driver(self.unregister_call, address)
        return undo

    def _unregister(self, host, handle):
        shared = host.registrations[self.api]
        if shared[0] == 1:
            shared[1]()                    # an error leaves the registration recorded
            del host.registrations[self.api]
        shared[0] -= 1

    @_scoped
    def _poll(self):
        completed = self.completed
        while self._events:
            ticket, event = self._events[0]
            status = self._driver.status("EventQuery", event)
            if status == self.not_ready:
                break
            if status != self.ready:
                raise TransferError(f"event query returned {status}")
            completed = ticket
            self._events.popleft()
            self._spare.append(event)
        return completed

    @_scoped
    def _idle(self):
        return self._driver.status("StreamQuery", self._stream) == self.ready

    @_scoped
    def _close(self):
        while self._events:
            self._driver("EventDestroy", self._events[-1][1])
            self._events.pop()
        while self._spare:
            self._driver("EventDestroy", self._spare[-1])
            self._spare.pop()
        if self._stream:
            self._driver("StreamDestroy", self._stream)
            self._stream = C.c_void_p()


class CudaEndpoint(_EventEndpoint):
    api = "cuda"
    register_call, unregister_call = "MemHostRegister_v2", "MemHostUnregister"
    event_flags = (0,)

    def __init__(self, ordinal):
        library = load_driver("cuda")
        driver = _Driver(library, "cu", {
            "StreamDestroy": "cuStreamDestroy_v2", "EventDestroy": "cuEventDestroy_v2",
            "CtxPushCurrent": "cuCtxPushCurrent_v2", "CtxPopCurrent": "cuCtxPopCurrent_v2",
            "DevicePrimaryCtxRelease": "cuDevicePrimaryCtxRelease_v2"})
        driver("Init", 0)
        library.cuMemcpyHtoDAsync_v2.argtypes = [C.c_uint64, C.c_void_p, C.c_size_t, C.c_void_p]
        library.cuMemcpyDtoHAsync_v2.argtypes = [C.c_void_p, C.c_uint64, C.c_size_t, C.c_void_p]
        library.cuMemFree_v2.argtypes = [C.c_uint64]
        library.cuMemAlloc_v2.argtypes = [C.c_void_p, C.c_size_t]
        library.cuMemHostRegister_v2.argtypes = [C.c_void_p, C.c_size_t, C.c_uint]
        library.cuMemHostUnregister.argtypes = [C.c_void_p]
        self._device = C.c_int()
        driver("DeviceGet", C.byref(self._device), ordinal)
        self._context = C.c_void_p()
        driver("DevicePrimaryCtxRetain", C.byref(self._context), self._device)
        try:
            super().__init__(f"cuda:{ordinal}", driver)
        except BaseException:
            driver("DevicePrimaryCtxRelease", self._device)
            raise

    @contextmanager
    def _scope(self):
        self._driver("CtxPushCurrent", self._context)
        try:
            yield
        finally:
            self._driver("CtxPopCurrent", C.byref(C.c_void_p()))

    def _undo_registration(self, address):
        # The registration belongs to this context, which must outlive every endpoint that shares it.
        driver, device, context = self._driver, self._device, C.c_void_p()
        driver("DevicePrimaryCtxRetain", C.byref(context), device)
        unregistered = False

        def undo():
            nonlocal unregistered
            if not unregistered:
                driver("CtxPushCurrent", context)
                try:
                    driver(self.unregister_call, address)
                finally:
                    driver("CtxPopCurrent", C.byref(C.c_void_p()))
                unregistered = True
            driver("DevicePrimaryCtxRelease", device)
        return undo

    @_scoped
    def _alloc(self, size):
        pointer = C.c_uint64()
        self._driver("MemAlloc_v2", C.byref(pointer), size)
        return pointer.value

    @_scoped
    def _free(self, handle):
        self._driver("MemFree_v2", handle)

    @_scoped
    def _upload(self, host, address, handle, offset, size):
        self._driver("MemcpyHtoDAsync_v2", handle + offset, address, size, self._stream)

    @_scoped
    def _download(self, host, address, handle, offset, size):
        self._driver("MemcpyDtoHAsync_v2", address, handle + offset, size, self._stream)

    def _close(self):
        super()._close()
        self._driver("DevicePrimaryCtxRelease", self._device)
        self._context = C.c_void_p()


class HipEndpoint(_EventEndpoint):
    api = "hip"
    register_call, unregister_call = "HostRegister", "HostUnregister"

    def __init__(self, ordinal):
        library = load_driver("hip")
        driver = _Driver(library, "hip", {})
        driver("Init", 0)
        self._ordinal = ordinal
        library.hipMemcpyHtoDAsync.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p]
        library.hipMemcpyDtoHAsync.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p]
        library.hipMalloc.argtypes = [C.c_void_p, C.c_size_t]
        library.hipFree.argtypes = [C.c_void_p]
        library.hipHostRegister.argtypes = [C.c_void_p, C.c_size_t, C.c_uint]
        library.hipHostUnregister.argtypes = [C.c_void_p]
        super().__init__(f"hip:{ordinal}", driver)

    @contextmanager
    def _scope(self):
        before = C.c_int()
        self._driver("GetDevice", C.byref(before))
        self._driver("SetDevice", self._ordinal)
        try:
            yield
        finally:
            self._driver("SetDevice", before)

    @_scoped
    def _alloc(self, size):
        pointer = C.c_void_p()
        self._driver("Malloc", C.byref(pointer), size)
        return pointer.value

    @_scoped
    def _free(self, handle):
        self._driver("Free", handle)

    @_scoped
    def _upload(self, host, address, handle, offset, size):
        self._driver("MemcpyHtoDAsync", handle + offset, address, size, self._stream)

    @_scoped
    def _download(self, host, address, handle, offset, size):
        self._driver("MemcpyDtoHAsync", address, handle + offset, size, self._stream)


class _ModuleEndpoint(Endpoint):
    """An endpoint whose compiled object implements alloc, free, register, copy and poll."""

    def __init__(self, name, native):
        super().__init__(name)
        self._native = native

    def _alloc(self, size):
        return self._native.alloc(size)

    def _free(self, handle):
        self._native.free(handle)

    def _register(self, host):
        return self._native.register_host(host.address, host.size) or None

    def _unregister(self, host, handle):
        self._native.unregister_host(handle)

    def _upload(self, host, address, handle, offset, size):
        self._native.upload(self._pinned.get(host, 0), address, address - host.address, handle, offset, size)

    def _download(self, host, address, handle, offset, size):
        self._native.download(self._pinned.get(host, 0), handle, offset, address, address - host.address, size)

    def _signal(self, ticket):
        self._native.signal(ticket)

    def _poll(self):
        return self._native.completed()

    def _idle(self):
        return self._native.idle()

    def _close(self):
        self._native.close()


class SyclEndpoint(_ModuleEndpoint):
    api = "sycl"

    def __init__(self, pci):
        import_module("shifter.installation.gpu_probes").prepare_level_zero()     # this may be the driver's first use
        module = import_module("shifter.installation.native_components").compiled_module("_transfer_sycl")
        super().__init__(f"sycl:{pci}", module.Endpoint(pci))


def open_endpoint(device, api) -> Endpoint:
    """An endpoint for a discovered PhysicalDevice through ``api``."""
    if api == "sycl":
        if device.vendor != "intel" or device.pci is None:
            raise TransferError(f"{device.key} has no SYCL path")
        return SyclEndpoint(device.pci)          # SYCL finds its device by PCI address
    view = device.view(api)
    if view is None:
        raise TransferError(f"{device.key} has no {api} view")
    if api == "cuda":
        return CudaEndpoint(view.ordinal)
    if api == "hip":
        return HipEndpoint(view.ordinal)
    raise TransferError(f"unknown backend {api!r}")
