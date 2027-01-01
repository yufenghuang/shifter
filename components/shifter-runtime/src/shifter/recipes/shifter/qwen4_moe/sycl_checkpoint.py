"""A sequence of a SYCL program as a prefix cache keeps it: its committed state in host memory, and back.

The recurrent states and the index are copied whole. Keys and values of a committed position never change, so a checkpoint takes those that an earlier
checkpoint of the same sequence holds from there, and copies only what came after.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from weakref import ref

import numpy as np

KEY = 128           # values of one block key of the attention index
ROW = 516           # bytes of one position's keys and values of one head pair


@dataclass(frozen=True, eq=False)
class Checkpoint:
    position: int
    size_bytes: int
    recurrent: dict             # layer -> bytes
    engram: bytes
    keys: tuple                 # ((first, last, {layer: bytes}), ...)
    index: dict                 # layer -> bytes
    history: tuple              # the last tokens, which the next Engram row reads

    def follows(self, tokens):
        return self.position == len(tokens) and self.history == tuple(tokens[len(tokens) - len(self.history):])

    def storage(self):
        """(key, bytes) of each piece of memory: later checkpoints of the sequence share the keys and values."""
        shared = [(id(part), sum(map(len, part.values()))) for *_, part in self.keys]
        return [(id(self), self.size_bytes - sum(size for _, size in shared)), *shared]


def _attention(program, slot):
    return {layer: state for (layer, owner), state in program._attn_states.items() if owner == slot}


def required_bytes(program, slot):
    """What a checkpoint of the sequence holds, but for its index, which is small. Asked while a rollback of the last round may still be due, so it touches no state."""
    states = sum(state.sequence_bytes for state, _ in program._gdn_layers.values())
    return states + program.positions[slot] * ROW * program.config["num_key_value_heads"] * len(_attention(program, slot))


def _kept_keys(program, slot):
    """The keys and values that an earlier checkpoint of the sequence holds."""
    before = program._kept_prefix.get(slot, lambda: None)()
    return before.keys if before is not None and before.position <= program.positions[slot] else ()


def measured_bytes(program, slot):
    """(bytes, bytes that no earlier checkpoint of the sequence holds) of a checkpoint made now, but for its index."""
    whole = required_bytes(program, slot)
    return whole, whole - sum(len(data) for *_, part in _kept_keys(program, slot) for data in part.values())


@contextmanager
def exports(device):
    """The parts asked for inside come in one stream at the end. If anything fails, the store forgets them all and works as before."""
    device.begin_export()
    try:
        yield
        device.finish_export()
    except BaseException:
        device.abort_export()
        raise


def save(program, slot, budget):
    """The committed state of a sequence, or None where it has none or needs more than ``budget`` bytes. Nothing of it may be under way."""
    position, device = program.positions[slot], program.weights.device
    if not position or required_bytes(program, slot) > budget:
        return None
    attention = _attention(program, slot)
    keys = _kept_keys(program, slot)
    first = keys[-1][1] if keys else 0
    with exports(device):
        if first < position:
            keys += ((first, position, {layer: device.export_attention(state, first, position) for layer, (state, _) in attention.items()}),)
        recurrent = {layer: device.export_gdn(state, slot) for layer, (state, _) in program._gdn_layers.items()}
        engram = device.export_ple(program._ple, slot)
        index = {layer: device.export_index(index, position) for layer, (_, index) in attention.items() if index is not None}
    size = len(engram) + sum(map(len, recurrent.values())) + sum(map(len, index.values())) + sum(len(data) for *_, part in keys for data in part.values())
    kept = Checkpoint(position, size, recurrent, engram, keys, index, tuple(program._history[slot]))
    program._kept_prefix[slot] = ref(kept)
    return kept


def index_keys(data, blocks):
    """The finished keys of an exported index as BF16 bits, [blocks][128], before the rotation that the engine quantizes them behind. That rotation
    (Hadamard, orthonormal) is its own inverse."""
    codes = np.frombuffer(data, np.int8, blocks * KEY).reshape(blocks, KEY).astype(np.float32)
    gains = np.frombuffer(data, np.float16, blocks, blocks * KEY).astype(np.float32)
    values = codes * gains[:, None]
    step = 1
    while step < KEY:
        pairs = values.reshape(blocks, -1, 2, step)
        values = np.stack((pairs[:, :, 0] + pairs[:, :, 1], pairs[:, :, 0] - pairs[:, :, 1]), axis=2).reshape(blocks, KEY)
        step *= 2
    return bf16(values * np.float32(KEY ** -0.5))


def bf16(values):
    """FP32 to BF16 bits, to the nearest, ties to even."""
    bits = np.ascontiguousarray(values, np.float32).view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def planes(program, slot, layers):
    """What the native prefill needs through the host to go on from the committed state of a sequence (InProcessPrefill::adopt). It reads the keys, values
    and recurrent states from the buffers it is bound to, so what still lies beside those is put into them first."""
    position, device, found = program.positions[slot], program.weights.device, {}
    for layer in layers:
        if program.config["layer_types"][layer] == "linear_attention":
            state, _ = program._gdn_entry(layer)
            state._prefill_buffers(slot)
        else:
            _, index = program._attention_state(layer, slot)
            found[f"{layer}.keys"] = index_keys(device.export_index(index, position), position // program.index_ratio).tobytes()
    if program.ple_layer in layers:
        found["ple"] = bf16(np.frombuffer(device.export_ple(program._ple, slot), np.float32)).tobytes()
    return found


def restore(program, slot, kept):
    """Put a sequence that was just reset behind the kept text. If it fails, only this slot is unfinished: it has no position, and its next lease resets it."""
    if program.positions[slot]:
        raise ValueError("a checkpoint goes into a fresh sequence")
    device = program.weights.device
    for layer, data in kept.recurrent.items():
        state, _ = program._gdn_entry(layer)
        size = state._prefill_buffers(slot)[0][3]
        device._import_prefill(state, None, None, None, kept.position, memoryview(data)[:size], memoryview(data)[size:], slot)
    device._import_prefill(None, program._ple_state(), None, None, kept.position, kept.engram, b"", slot)
    for first, _, part in kept.keys:
        for layer, data in part.items():
            device.import_attention(program._attention_state(layer, slot)[0], first, data)
    for layer, data in kept.index.items():
        device.import_index(program._attention_state(layer, slot)[1], kept.position, data)
    program.changes += 1
    program._history[slot], program.positions[slot] = kept.history, kept.position
    program._kept_prefix[slot] = ref(kept)
