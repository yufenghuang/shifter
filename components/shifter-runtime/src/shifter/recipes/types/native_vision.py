"""A vision tower on one CUDA or HIP GPU (regions/shared/{cuda,hip}/vision), independent of any language model on it."""
from __future__ import annotations

import numpy as np

from .native_runtime import native_module


def precisions(codec):
    """The arithmetic a file of this codec may run in. The first keeps the weights on the card as the file stores them and is the
    default; the others hold more memory and run only when a profile names them. `packed` is SQ4 planes as stored and `int8` SQ8
    codes, both with one scale an activation row and INT32 sums. `int8` of an SQ4 file expands its codes, `bf16` decodes a
    quantized file to the original basis, and `int8-blas` is a baseline for measurements."""
    return {"BF16": ("bf16",), "SQ4": ("packed", "int8", "bf16", "int8-blas")}.get(codec, ("int8", "bf16", "int8-blas"))


def paired_rows(heads, half=36):
    """The order of a QKV matrix's rows that puts the two outputs of a rotated pair 8 rows apart (`fused_qkv`)."""
    pairs = np.arange(3 * heads * half)
    first = pairs // half * 2 * half + pairs % half
    order = np.empty(2 * len(pairs), np.int64)
    rows = pairs // 8 * 16 + pairs % 8
    order[rows], order[rows + 8] = first, first + half
    return order


def _padded(plane, columns):
    out = np.zeros((plane.shape[0], columns), plane.dtype)
    out[:, :plane.shape[1]] = plane
    return out


def _shape(native, shape):
    return native.VisionShape(**{name: getattr(shape, name) for name in (
        "layers", "width", "heads", "hidden", "patch", "merge", "table", "output", "int8_scores", "eps", "theta")}, exact=set(shape.exact))


def required_bytes(shape, patches, precision, view):
    module = native_module(view.api)
    native = _shape(module, shape)
    return module.VisionEncoder.weight_bytes(native, precision) + module.VisionEncoder.scratch_bytes(native, precision, patches)


class NativeVisionEncoder:
    def __init__(self, shape, path, view, patches, limit, precision):
        """`limit`: device bytes this encoder may hold, its own grant beside those of the language model."""
        from shifter.weights.companion_banks import CompanionWeights

        self.shape = shape
        device, module = view.ordinal, native_module(view.api)
        memory = module.device_memory(device)
        used = memory["total"] - memory["free"]
        budget = module.MemoryBudget(limit, 1 << 30, False, False, module.DeviceLedger(device, used + limit),
                                    module.HostLedger(1 << 30))
        self._native = module.VisionEncoder(_shape(module, shape), precision, device, patches, budget)
        try:
            weights = CompanionWeights(path)
            for name in weights:
                exact = precision == "bf16" or not shape.quantizes(name.rsplit(".", 1)[0])
                if not exact and name in weights.banks:
                    self._load_bank(weights, name, precision)
                elif name.endswith(".weight") and weights.matrix(name):
                    self._native.load(name, weights.fp16(name, shape.columns(name)))
                elif name.endswith("attn_qkv.bias") and not exact and precision != "int8-blas":
                    self._native.load(name, weights.original(name).view(np.float32)[paired_rows(shape.heads)])
                else:
                    self._native.load(name, np.ascontiguousarray(weights.original(name)))
            self._native.finish_loading()
        except BaseException:
            self.close()
            raise

    def _load_bank(self, weights, name, precision):
        bank = weights.banks[name]
        rows, columns = bank.shape
        wide = -(-columns // 128) * 128
        order = paired_rows(self.shape.heads) if "attn_qkv" in name and precision != "int8-blas" else slice(None)
        codes, scales, signs = weights.codes(name)
        if signs is None:
            raise ValueError(f"{name} is stored without a rotation, which quantized encoder arithmetic needs: use the current projector file or precision bf16")
        if precision == "packed":
            planes = weights.planes(name)
            self._native.load(name, _padded(np.asarray(planes["q"]).reshape(rows, -1)[order], wide // 2))
            self._native.load(name + ".states", _padded(np.asarray(planes["r"]).reshape(rows, -1)[order], wide // 16))
        else:
            self._native.load(name, _padded(codes[order], wide))
        self._native.load(name + ".scale", np.ascontiguousarray(scales[order]))
        self._native.load(name + ".signs", signs.astype(np.float32))

    @property
    def bytes(self):
        return self._native.bytes if self._native is not None else 0

    @property
    def device_seconds(self):
        return self._native.device_seconds

    def encode(self, image):
        rows = np.empty((image.rows, self.shape.output), np.uint16)
        self._native.encode(image.pixels, *image.grid, rows, image.pixels.shape[1], self.shape.output)
        return rows

    def profile(self, image):
        """Milliseconds by step of one image. Every step is synchronized, which adds some microseconds to each."""
        self._native.profile(True)
        try:
            self.encode(image)
            return {name: 1e3 * seconds for name, seconds in self._native.costs.items()}
        finally:
            self._native.profile(False)

    def close(self):
        self._native = None


def open_encoder(shape, path, view, patches, limit, precision):
    return NativeVisionEncoder(shape, path, view, patches, limit, precision)
