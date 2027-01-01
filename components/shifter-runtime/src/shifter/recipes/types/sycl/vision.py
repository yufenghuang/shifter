"""The vision tower on an Intel GPU: the shared driver (types/sycl/vision_driver.py) with the SYCL engine and its Xe2 kernels."""
from __future__ import annotations

from types import SimpleNamespace

from .vision_driver import TowerEncoder as _TowerEncoder
from .vision_driver import precisions, required_bytes
from .turn import TurnTaking, turn_of

__all__ = ["TowerEncoder", "open_encoder", "precisions", "required_bytes"]


class TowerEncoder(_TowerEncoder):
    NARROW = {}                         # its products choose their tiles themselves

    def __init__(self, native, shape, path, uuid, *options):
        self.turn = turn_of(uuid)       # a model on the same GPU shares it
        super().__init__(native, shape, path, uuid, *options)

    def close(self):
        with self.turn:
            super().close()


def open_encoder(shape, path, view, patches, limit, precision):
    from shifter.installation.gpu_probes import prepare_level_zero

    prepare_level_zero()                # the driver reads its environment at the process's first call
    from shifter.installation.native_components import compiled_module

    _sycl_intel = compiled_module("_sycl_intel")

    turn = turn_of(view.uuid)

    def store(*args, **options):
        with turn:
            return TurnTaking(_sycl_intel.WeightStore(*args, **options), turn)

    native = SimpleNamespace(HostLedger=_sycl_intel.HostLedger, WeightStore=store)
    return TowerEncoder(native, shape, path, view.uuid, patches, limit, precision)
