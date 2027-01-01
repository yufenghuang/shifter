"""The DFlash2 drafter's weights, from the original BF16 safetensors or the published SQ4 and SQ8 GGUF files.

Every source answers in the names and shapes of the original checkpoint. weights/companion_banks.py describes the quantized
matrices. Norms, convolution bases and the selector are stored exactly.
"""
from __future__ import annotations

import json
from pathlib import Path
import struct

import numpy as np

from shifter.weights.companion_banks import codec_name, quantized_banks
from shifter.weights.ggml_codecs import bf16_bits

_LAYER = {
    "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj", "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm",
    "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
    "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm",
    "attn_conv_proj": "attention_conv.kernel_projection", "ffn_conv_proj": "mlp_conv.kernel_projection",
}
_GLOBAL = {
    "fc.weight": "fc.weight", "enc.output_norm.weight": "hidden_norm.weight", "output_norm.weight": "norm.weight",
    "selector_hidden.weight": "candidate_selector.hidden_projection.weight",
    "selector_predecessor.weight": "candidate_selector.predecessor_codebook",
    "selector_successor.weight": "candidate_selector.successor_codebook",
}


def original_name(name):
    """A GGUF tensor's name in the original checkpoint."""
    if name in _GLOBAL:
        return _GLOBAL[name]
    head, layer, rest = (name.split(".", 2) + ["", ""])[:3]
    if head != "blk" or not layer.isdecimal():
        raise ValueError(f"unknown DFlash2 tensor {name}")
    if rest in ("attn_conv_base", "ffn_conv_base"):
        return f"layers.{layer}.{'attention' if rest.startswith('attn') else 'mlp'}_conv.base_kernel"
    part, _, suffix = rest.rpartition(".")
    if suffix != "weight" or part not in _LAYER:
        raise ValueError(f"unknown DFlash2 tensor {name}")
    return f"layers.{layer}.{_LAYER[part]}.weight"


class SafetensorsDrafter:
    codec = "BF16"
    banks = {}                      # matrices the file stores quantized

    def __init__(self, path):
        with open(path, "rb") as handle:
            (size,) = struct.unpack("<Q", handle.read(8))
            header = json.loads(handle.read(size))
        self.metadata = {}
        self._tensors = {name: (meta["dtype"], tuple(meta["shape"]), *(8 + size + at for at in meta["data_offsets"]))
                         for name, meta in header.items() if name != "__metadata__"}
        for name, (dtype, *_) in self._tensors.items():
            if dtype != "BF16":
                raise ValueError(f"drafter tensor {name} is {dtype}, expected BF16")
        self._map = np.memmap(path, dtype=np.uint8, mode="r")
        self.shapes = {name: entry[1] for name, entry in self._tensors.items()}

    def bf16(self, name):
        _, shape, first, last = self._tensors[name]
        return self._map[first:last].view(np.uint16).reshape(shape)


class GgufDrafter:
    def __init__(self, path):
        from shifter.weights.companions import DRAFTER, inspect_companion

        file = inspect_companion(path, DRAFTER, "dflash2")
        self.metadata = file.metadata
        self._map = self.data = np.memmap(path, dtype=np.uint8, mode="r")
        self.banks = drafter_banks(file)
        self._raw = {original_name(name): tensor for name, tensor in file.tensors.items() if ".shifter." not in name}
        self.shapes = {name: item.shape for name, item in (*self._raw.items(), *self.banks.items())}
        self.codec = codec_name(self.banks)

    def codes(self, name):
        """A quantized matrix as the file stores it: (INT8 codes, FP32 row scales, INT8 signs of its basis or None)."""
        bank = self.banks[name]
        if bank.block not in (1, 512):
            raise ValueError(f"{name} is stored in blocks of {bank.block}, not 512")
        return bank.codes(self._map)

    def bf16(self, name):
        if name in self.banks:
            return self.banks[name].bf16(self._map)
        tensor = self._raw[name]
        plane = self._map[tensor.offset:tensor.offset + tensor.nbytes]
        values = plane.view("<u2") if tensor.type == 30 else bf16_bits(plane.view("<f4"))
        return values.reshape(tensor.shape)


def drafter_banks(file):
    """The quantized matrices of a DFlash2 GGUF by original name."""
    return {original_name(name): bank for name, bank in quantized_banks(file).items()}


def open_drafter(path):
    """The drafter's weights by the names of the original checkpoint, whatever file holds them."""
    return (GgufDrafter if Path(path).suffix.lower() == ".gguf" else SafetensorsDrafter)(path)
