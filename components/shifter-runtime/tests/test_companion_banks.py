"""Quantized matrices of companion files: decoding, bases and refusals."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from shifter.weights.companion_banks import SQ4, SQ8, codec_name, expand_sq4, quantized_banks
from shifter.weights.ggml_codecs import bf16_bits, bf16_values
from shifter.weights.gguf import Tensor


def bank_file(codec, basis, rows=3, columns=1024, seed=0):
    """A companion with one matrix `m`, its mapped bytes, and the matrix by the definition of the format."""
    rng = np.random.default_rng(seed)
    scales = rng.uniform(0.5, 2, rows).astype(np.float32)
    planes = {"co": bf16_bits(scales).view(np.uint8)}
    if codec == SQ8:
        codes = rng.integers(-128, 128, (rows, columns), np.int8)
        planes["q"] = codes.view(np.uint8).reshape(-1)
    else:
        base, append, shift = rng.integers(-8, 8, (rows, columns)), *rng.integers(0, 2, (2, rows, columns // 4))
        codes = (2 * base + np.repeat(append, 4, 1)) << np.repeat(shift, 4, 1)
        nibbles, states = (base & 15).astype(np.uint8), (append | shift << 1).astype(np.uint8)
        planes["q"] = (nibbles[:, ::2] | nibbles[:, 1::2] << 4).reshape(-1)
        planes["r"] = sum(states[:, i::4] << 2 * i for i in range(4)).astype(np.uint8).reshape(-1)
    wanted = codes * bf16_values(bf16_bits(scales))[:, None]
    block = int(basis[1:]) if basis != "identity" else 1
    if block > 1:
        signs = rng.choice(np.array([-1, 1], np.int8), columns)
        planes["signs"] = signs.view(np.uint8)
        hadamard = np.array([[(-1) ** bin(i & j).count("1") for j in range(block)] for i in range(block)]) / np.sqrt(block)
        wanted = (wanted.reshape(rows, -1, block) @ hadamard).reshape(rows, columns) * signs
    tensors, at, data = {}, 0, []
    for name, plane in planes.items():
        tensors[f"m.shifter.{name}"] = Tensor((plane.size,), 24, at, plane.size)
        data.append(plane)
        at += plane.size
    entry = {"shape": [rows, columns], "codec": codec, "basis": basis, "rotation_block": block if block > 1 else 512,
             "fields": {name: {"tensor": f"m.shifter.{name}"} for name in planes}}
    file = SimpleNamespace(path=Path("x.gguf"), tensors=tensors, metadata={"shifter.projection_bank_map": json.dumps({"m": entry})})
    return file, np.concatenate(data), wanted, codes, entry


@pytest.mark.parametrize("codec", [SQ8, SQ4])
@pytest.mark.parametrize("basis", ["identity", "H128", "H512"])
def test_a_matrix_decodes_by_the_definition_of_its_format(codec, basis):
    file, data, wanted, codes, _ = bank_file(codec, basis)
    banks = quantized_banks(file)
    np.testing.assert_array_equal(banks["m"].codes(data)[0], codes)
    np.testing.assert_allclose(bf16_values(banks["m"].bf16(data)), wanted, rtol=2 ** -8, atol=2e-3)
    assert codec_name(banks) == codec[:3]


@pytest.mark.parametrize("change", [{"codec": "SQ5"}, {"basis": "H64"}, {"rotation_block": 256}, {"shape": [3, 1000]}, {"shape": [4, 1024]}])
def test_an_unknown_or_damaged_layout_is_refused(change):
    file, _, _, _, entry = bank_file(SQ4, "H128")
    file.metadata["shifter.projection_bank_map"] = json.dumps({"m": {**entry, **change}})
    with pytest.raises(ValueError):
        quantized_banks(file)


def test_planes_must_belong_to_a_matrix():
    file, *_ = bank_file(SQ8, "H128")
    file.tensors["n.shifter.q"] = file.tensors["m.shifter.q"]
    with pytest.raises(ValueError, match="no matrix"):
        quantized_banks(file)


def test_every_sq4_code_fits_int8():
    states = np.arange(4, dtype=np.uint8).reshape(4, 1) * 0b01010101
    codes = expand_sq4(np.full((4, 8), 0x78, np.uint8), states, 16)
    assert codes.min() == -32 and codes.max() == 30
