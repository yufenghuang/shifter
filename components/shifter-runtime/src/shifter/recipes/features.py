"""Hidden rows of the target that a drafter reads, collected from whichever stages compute them.

A drafter declares what it needs (`FeatureSpec`); the recipe's stage kernels know how to capture it. A stage keeps the rows
of the layers it owns in memory of its own, addressed by position, and the collector copies committed rows through one
bounded host buffer when the drafter asks for them. Moving a layer cut changes which stage supplies a layer and nothing
else. Rows of a verification window stay in the producer until they are committed, so a drafter never sees rejected ones.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from threading import Lock

import numpy as np

from shifter.runtime.transfer import HostBuffer

DTYPES = {"bf16": np.uint16, "fp32": np.float32}


@dataclass(frozen=True)
class FeatureSpec:
    """One row per position and layer. ``representation`` names the extraction point; the recipe defines it."""

    layers: tuple[int, ...]
    representation: str
    elements: int
    history: int                # committed positions a drafter may still ask for
    dtype: str = "bf16"

    def __post_init__(self):
        if not self.layers or list(self.layers) != sorted(set(self.layers)) or self.layers[0] < 0:
            raise ValueError("feature layers must be distinct and in order")
        if self.elements < 1 or self.history < 1 or self.dtype not in DTYPES:
            raise ValueError("invalid feature shape")

    @property
    def row_bytes(self):
        return self.elements * np.dtype(DTYPES[self.dtype]).itemsize


def producers(spec, stages, check=lambda index, layers: None):
    """The stage index that computes each requested layer. ``stages`` have ``first_layer`` and ``stop_layer``.

    ``check(index, layers)`` returns why a stage cannot capture these layers, or None."""
    owners = {}
    for layer in spec.layers:
        owner = next((i for i, stage in enumerate(stages) if stage.first_layer <= layer < stage.stop_layer), None)
        if owner is None:
            raise ValueError(f"no stage computes layer {layer}, which the drafter reads")
        owners[layer] = owner
    for index in sorted(set(owners.values())):
        layers = tuple(layer for layer, owner in owners.items() if owner == index)
        if reason := check(index, layers):
            stage = stages[index]
            raise ValueError(f"the stage of layers {stage.first_layer}:{stage.stop_layer} cannot supply the drafter's "
                             f"features of layers {', '.join(map(str, layers))}: {reason}")
    return owners


class FeatureCollector:
    """Committed feature rows of every sequence.

    ``kernels[i].capture_features(spec, layers, max_window)`` starts capturing and returns how many positions the stage
    keeps; ``kernels[i].read_features(slot, layer, first, last, out)`` copies rows into host memory. The host
    buffer is charged to ``account``.

    A read may have to wait for the stage, which could be verifying another sequence's window by then. A stage with
    ``copies_windows`` therefore copies each window's rows as soon as it has verified them: it calls its
    ``window_done(slots, positions, width)`` once per call of its verification, in order. `open_window` announces a window
    before that. A copy serves reads only if it was made for the window that is open, and only up to the accepted rows;
    anything else is read from the stage.
    """

    CHUNK = 256                 # positions copied at a time

    def __init__(self, spec, stages, kernels, slots, max_window, account=None):
        self.spec = spec
        self.owners = producers(spec, stages)
        self.kernels = kernels
        for index in sorted(set(self.owners.values())):
            layers = tuple(layer for layer, owner in self.owners.items() if owner == index)
            kept = kernels[index].capture_features(spec, layers, max_window)
            if kept < spec.history + max_window:
                raise ValueError(f"a stage keeps {kept} feature rows; {spec.history} committed ones and a window of "
                                 f"{max_window} need {spec.history + max_window}")
        ahead = [index for index in sorted(set(self.owners.values())) if getattr(kernels[index], "copies_windows", False)]
        copied = [i for i, layer in enumerate(spec.layers) if self.owners[layer] in ahead]
        size = len(spec.layers) * self.CHUNK * spec.row_bytes
        extra = len(copied) * slots * max_window * spec.row_bytes
        self._memory = HostBuffer(size + extra, account)    # rounded up to whole pages
        self._host = self._memory.array[:size].view(DTYPES[spec.dtype]).reshape(len(spec.layers), self.CHUNK, spec.elements)
        windows = self._memory.array[size:size + extra].view(DTYPES[spec.dtype]).reshape(
            len(copied), slots, max_window, spec.elements)
        self._windows = dict(zip(copied, windows))          # layer's index -> [slot, row of the window, element]
        self._lock = Lock()
        self._opened = [0] * slots                          # windows announced for each slot
        self._open = [None] * slots                         # first position of the slot's window until it is committed
        self._done = {index: [0] * slots for index in ahead}            # windows each stage has verified
        self._held = {index: [(0, 0)] * slots for index in ahead}       # positions whose rows the copy holds
        for index in ahead:
            kernels[index].window_done = partial(self._copy_window, index)
        self._committed = [0] * slots
        self._generation = [0] * slots
        self.statistics = {"feature_rows": 0, "feature_bytes": 0}

    def reset(self, slot):
        """A new sequence takes the slot. Readers of the old one are refused from now on."""
        self._close_window(slot, None)
        self._committed[slot] = 0
        self._generation[slot] += 1

    def resume(self, slot, position):
        """The sequence goes on at `position`: rows from there on are committed, none before."""
        self.reset(slot)
        self._committed[slot] = position

    def generation(self, slot):
        return self._generation[slot]

    def committed(self, slot):
        return self._committed[slot]

    def commit(self, slot, start, count, path=None):
        """``path``: the rows of the open window that stay, where it was a draft tree; every stage moves them to their positions in its commit. True if a
        later read has to wait for that commit, because no copy holds them."""
        if start != self._committed[slot] or count < 0:
            raise ValueError(f"features of slot {slot} are committed up to {self._committed[slot]}, not {start}")
        held = self._close_window(slot, start + count if self._open[slot] == start else None, path)
        self._committed[slot] = start + count
        return bool(path) and not held

    # ---- rows of a window, copied when a stage has verified it ----

    def open_window(self, slot, start):
        """The next window the stages verify for the slot. Every stage's older copy is void: its rows may change."""
        with self._lock:
            self._opened[slot] += 1
            self._open[slot] = start
            for held in self._held.values():
                held[slot] = (0, 0)

    def _close_window(self, slot, end, path=None):
        """Whether the copies hold every row up to ``end``."""
        with self._lock:
            self._open[slot] = None
            if path and end is not None:
                for i, layer in enumerate(self.spec.layers):
                    if self.owners[layer] in self._held and self._held[self.owners[layer]][slot][1]:
                        self._windows[i][slot, :len(path)] = self._windows[i][slot, list(path)]
            for held in self._held.values():
                first, last = held[slot]
                held[slot] = (first, min(last, end)) if end is not None and first < end else (0, 0)
            return end is not None and all(index in self._held and self._held[index][slot][1] == end for index in self.owners.values())

    def _copy_window(self, index, slots, positions, width):
        for slot, start in zip(slots, positions):
            with self._lock:
                self._done[index][slot] += 1
                current = self._done[index][slot]
                wanted = current == self._opened[slot] and self._open[slot] == start
            if not wanted:
                continue
            for i, layer in enumerate(self.spec.layers):
                if self.owners[layer] == index:
                    self.kernels[index].read_features(slot, layer, start, start + width, self._windows[i][slot, :width])
            with self._lock:
                if current == self._opened[slot] and self._open[slot] == start:         # else it was committed meanwhile
                    self._held[index][slot] = (start, start + width)

    def _rows_of(self, i, layer, slot, first, last, out):
        index = self.owners[layer]
        if index in self._held:
            with self._lock:
                low, high = self._held[index][slot]
                if low <= first and last <= high:
                    at = first - low
                    out[:] = self._windows[i][slot, at:at + last - first]
                    return
        self.kernels[index].read_features(slot, layer, first, last, out)

    def rows(self, slot, first, last, generation=None):
        """Yield ``(position, rows)`` with rows ``[layers, count, elements]`` for the committed positions first..last-1.
        A chunk is valid until the next one is asked for. The rows belong to the sequence that holds the slot at this
        call, or to ``generation`` if it is given: once another sequence takes the slot, no further chunk is delivered."""
        end, held = self._committed[slot], self._generation[slot]
        self._check_owner(slot, held if generation is None else generation)
        if not max(0, end - self.spec.history) <= first <= last <= end:
            raise ValueError(f"feature rows {first}:{last} of slot {slot} are not committed or no longer kept "
                             f"(committed {end}, history {self.spec.history})")
        return self._read(slot, first, last, held)

    def _check_owner(self, slot, generation):
        if generation != self._generation[slot]:
            raise RuntimeError(f"slot {slot} belongs to another sequence now")

    def _read(self, slot, first, last, generation):
        for at in range(first, last, self.CHUNK):
            stop = min(at + self.CHUNK, last)
            self._check_owner(slot, generation)
            for i, layer in enumerate(self.spec.layers):
                self._rows_of(i, layer, slot, at, stop, self._host[i, :stop - at])
            self._check_owner(slot, generation)         # the slot may have been given away during the copy
            self.statistics["feature_rows"] += (stop - at) * len(self.spec.layers)
            self.statistics["feature_bytes"] += (stop - at) * len(self.spec.layers) * self.spec.row_bytes
            yield at, self._host[:, :stop - at]

    def close(self):
        for index in self._held:
            self.kernels[index].window_done = None
        self._host = self.kernels = None
        self._windows, self._held = {}, {}
        memory, self._memory = self._memory, None
        if memory is not None:
            memory.close()
