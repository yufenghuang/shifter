"""Quantized matrices of a companion GGUF (`shifter.projection_bank_map`), as the published drafters and projectors store them.

A row is `scale * codes` in a signed Hadamard basis: `w = signs * H(codes * scale)`, with blocks of the size its entry
declares, or no basis at all (`identity`). The SQ8 codes are INT8. An SQ4-G4A1S1 code is `(2 * base + append) << shift`,
with a signed 4-bit base per weight and one append and one shift bit per group of four.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Mapping

import numpy as np

from .ggml_codecs import bf16_bits, bf16_values
from .hadamard import inverse_signed_hadamard

SQ4, SQ8 = "SQ4-G4A1S1", "SQ8"
_BASES = {"identity": 1, "H128": 128, "H512": 512}


def expand_sq4(base, states, columns):
    """INT8 codes of SQ4-G4A1S1 planes: two bases per byte, four 2-bit states per byte, the first in the low bits."""
    rows = base.shape[0]
    nibbles = np.stack((base & 15, base >> 4), axis=-1).reshape(rows, columns).view(np.int8)
    nibbles = ((nibbles ^ 8) - 8).astype(np.int8)
    groups = np.stack([states >> shift & 3 for shift in (0, 2, 4, 6)], axis=-1).reshape(rows, columns // 4, 1).view(np.int8)
    codes = nibbles.reshape(rows, columns // 4, 4) * np.int8(2) + (groups & 1)
    return (codes << (groups >> 1)).reshape(rows, columns)


@dataclass(frozen=True)
class Bank:
    codec: str
    shape: tuple[int, int]          # output rows, input columns
    block: int                      # of the Hadamard basis; 1 for the original one
    fields: Mapping[str, Any]       # plane -> weights.gguf.Tensor

    def planes(self, data):
        """The stored planes in the mapped file `data`: codes `q`, for SQ4 also states `r`, row scales `co`, input `signs`."""
        return {name: data[tensor.offset:tensor.offset + tensor.nbytes] for name, tensor in self.fields.items()}

    def codes(self, data):
        """(INT8 codes [rows, columns], FP32 row scales, INT8 input signs or None)."""
        rows, columns = self.shape
        planes = self.planes(data)
        if self.codec == SQ8:
            codes = planes["q"].view(np.int8).reshape(rows, columns)
        else:
            codes = expand_sq4(np.asarray(planes["q"]).reshape(rows, -1), np.asarray(planes["r"]).reshape(rows, -1), columns)
        return codes, bf16_values(planes["co"].view("<u2")), planes["signs"].view(np.int8) if self.block > 1 else None

    def bf16(self, data, columns=None):
        """The first `columns` of the matrix in its original basis, as BF16 words. The others pad its rows to whole blocks."""
        codes, scales, signs = self.codes(data)
        values = codes * scales[:, None]
        values = values if signs is None else inverse_signed_hadamard(values, signs, self.block)
        return bf16_bits(np.ascontiguousarray(values[:, :columns]))


def quantized_banks(file):
    """name -> Bank of every quantized matrix of a companion, each plane checked against its declared layout."""
    name = file.path.name
    try:
        declared = json.loads(file.metadata.get("shifter.projection_bank_map", "{}"))
        entries = {key: entry for key, entry in declared.items() if entry.get("codec") not in ("BF16", "F32")}
    except (ValueError, AttributeError):
        raise ValueError(f"{name} has an unreadable table of quantized matrices") from None
    banks = {}
    for key, entry in entries.items():
        codec, block = entry.get("codec"), _BASES.get(entry.get("basis"))
        if codec not in (SQ4, SQ8) or block is None or (block > 1 and entry.get("rotation_block") != block):
            raise ValueError(f"{name} stores {key} as {codec} in basis {entry.get('basis')}, which is not supported")
        rows, columns = shape = tuple(entry["shape"])
        if columns % block or columns % 16:
            raise ValueError(f"{name}: matrix {key} is not a whole number of blocks wide")
        sizes = {"q": rows * columns // (1 if codec == SQ8 else 2), "co": rows * 2}
        if block > 1:
            sizes["signs"] = columns
        if codec == SQ4:
            sizes["r"] = rows * columns // 16
        if entry["fields"].keys() != sizes.keys():
            raise ValueError(f"{name}: matrix {key} has the wrong {codec} planes")
        fields = {}
        for field, size in sizes.items():
            tensor = file.tensors.get(entry["fields"][field]["tensor"])
            if tensor is None or tensor.type != 24 or tensor.nbytes != size:
                raise ValueError(f"{name}: plane {key}.{field} is missing or has the wrong size")
            fields[field] = tensor
        banks[key] = Bank(codec, shape, block, fields)
    used = {tensor["tensor"] for entry in entries.values() for tensor in entry["fields"].values()}
    if stray := {key for key in file.tensors if ".shifter." in key} - used:
        raise ValueError(f"{name} has planes of no matrix: {', '.join(sorted(stray)[:4])}")
    return banks


def codec_name(banks):
    """What a report calls the quantization of a file: BF16, SQ4, SQ8 or mixed."""
    names = {bank.codec.split("-")[0] for bank in banks.values()} or {"BF16"}
    return names.pop() if len(names) == 1 else "mixed"


class CompanionWeights:
    """The mapped tensors of a companion file by name, whatever its quantization."""

    def __init__(self, path):
        from .companions import inspect_companion

        file = inspect_companion(path)
        self._map = np.memmap(path, dtype=np.uint8, mode="r")
        self.plain = {name: tensor for name, tensor in file.tensors.items() if ".shifter." not in name}
        self.banks = quantized_banks(file)
        self.codec = codec_name(self.banks)

    def __iter__(self):
        return iter((*self.plain, *self.banks))

    def raw(self, name):
        """The bytes of an unquantized tensor."""
        tensor = self.plain[name]
        return self._map[tensor.offset:tensor.offset + tensor.nbytes]

    def original(self, name, columns=None):
        """The bytes of a tensor in its original basis: a quantized matrix is decoded to BF16, without what pads its `columns`."""
        return self.raw(name) if name in self.plain else self.banks[name].bf16(self._map, columns).view(np.uint8).reshape(-1)

    def matrix(self, name):
        """Whether a tensor is a BF16 or quantized matrix."""
        return name in self.banks or self.plain[name].type == 30

    def fp16(self, name, columns=None):
        """A matrix in its original basis as FP16, which holds every BF16 value of a projector's range."""
        return bf16_values(self.original(name, columns).view("<u2")).astype(np.float16)

    def codes(self, name):
        return self.banks[name].codes(self._map)

    def planes(self, name):
        return self.banks[name].planes(self._map)
