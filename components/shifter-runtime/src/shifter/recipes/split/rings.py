"""How each engine keeps the block inputs a drafter reads: one ring of BF16 rows per sequence and layer.

The other side of `shifter.recipes.features`. A row lies at its position modulo the ring's length. The rows of a
verification window are written like any others; they become readable when the collector is told they are committed, and
the next window overwrites rejected ones.
"""
import ctypes

import numpy as np

POSITIONS = 4096


def unsupported(spec, layers, width=None):
    """Why an engine cannot capture these layers, or None. Any layer can be recorded. ``width``: of the model's block inputs."""
    if spec.representation != "block-input" or width not in (None, spec.elements) or spec.dtype != "bf16":
        return "only whole BF16 block inputs are recorded"
    return None


def segments(first, last):
    """The ring ranges of positions first..last-1, each with its offset in the output."""
    at = 0
    while first < last:
        low = first % POSITIONS
        count = min(last - first, POSITIONS - low)
        yield low, low + count, at
        first, at = first + count, at + count


class NativeFeatures:
    """The native engine (CUDA or HIP) writes the requested layers to pinned host memory (16 MiB a layer and sequence, charged to the stage)."""

    def __init__(self, program, slots):
        self.program, self.slots, self.rows = program, slots, None

    def capture_features(self, spec, layers, max_window):
        if reason := unsupported(spec, layers):
            raise ValueError(reason)
        self.layers = tuple(layers)
        address = self.program.record_features(list(layers))
        count = self.slots * len(layers) * POSITIONS * spec.elements
        self.rows = np.ctypeslib.as_array((ctypes.c_uint16 * count).from_address(address)).reshape(
            self.slots, len(layers), POSITIONS, spec.elements)
        return POSITIONS

    def read_features(self, slot, layer, first, last, out):
        rows = self.rows[slot, self.layers.index(layer)]
        for low, high, at in segments(first, last):
            out[at:at + high - low] = rows[low:high]


class SyclFeatures:
    """The SYCL engine keeps the requested layers in VRAM (16 MiB a layer and sequence)."""

    PARKED = 8      # a packed step writes the rows of the other sequences behind a sequence's own

    def __init__(self, program, slots):
        self.program, self.slots = program, slots

    def capture_features(self, spec, layers, max_window):
        if reason := unsupported(spec, layers):
            raise ValueError(reason)
        self.width = spec.elements
        self.program.TAP_LAYERS = {layer: i for i, layer in enumerate(layers)}
        for slot in range(self.slots):
            self.program.enable_slot_taps(slot)
        return POSITIONS - self.PARKED

    def read_features(self, slot, layer, first, last, out):
        p = self.program
        base = p.TAP_LAYERS[layer] * POSITIONS
        for low, high, at in segments(first, last):
            values = p.weights.device.read_bytes(p._tap_rings[slot], (base + low) * self.width * 2, (high - low) * self.width * 2)
            out[at:at + high - low] = np.asarray(values, np.float32).view(np.uint16).reshape(-1, self.width)
