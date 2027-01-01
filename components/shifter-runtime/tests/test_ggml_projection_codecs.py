"""Portable GGUF projection conformance across all three codec families."""

import struct

import numpy as np
import pytest

from shifter.weights.ggml_codecs import Arithmetic, Codec, codec_for, decode_packed
from shifter.weights.ggml_projection import FEATURES, PROFILE, Reader
from shifter.weights.shifter_gguf import SCHEMA


def string(value):
    encoded = value.encode()
    return struct.pack("<Q", len(encoded)) + encoded


def write_gguf(path, metadata, tensors):
    # Independent GGUF writer for these conformance fixtures.
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata)))
    for name, kind, encoded in metadata:
        header += string(name) + struct.pack("<I", kind) + encoded
    payload = bytearray()
    for name, shape, dtype, data in tensors:
        header += string(name) + struct.pack("<I", len(shape))
        header += struct.pack("<" + "Q" * len(shape), *reversed(shape))
        header += struct.pack("<IQ", dtype, len(payload))
        payload += data + bytes(-len(data) % 32)
    path.write_bytes(header + bytes(-len(header) % 32) + payload)


def unsigned_array(values):
    return struct.pack("<IQ" + "I" * len(values), 4, len(values), *values)


@pytest.mark.parametrize("bits,group,append,shift,signed,drop,clamp", [
    (2, 4, 2, 0, True, 0, None),
    (3, 2, 1, 0, True, 0, None),
    (4, 8, 4, 0, True, 0, (-128, 127)),
    (2, 4, 1, 1, False, 0, None),
    (2, 8, 3, 1, False, 0, None),
    (3, 8, 2, 2, False, 0, None),
    (4, 16, 2, 2, False, 1, None),
    (5, 16, 2, 2, False, 2, None),
    (6, 8, 1, 1, False, 0, None),
    (3, 256, 2, 1, False, 0, None),
])
def test_grouped_codec_matches_shifter_quant(bits, group, append, shift, signed, drop, clamp):
    from shifter_quant import Format, QuantizedTensor

    codec = Codec(bits, group, append, shift)
    assert codec_for(codec.file_type) == codec
    bounds = [0, 0, 0] if clamp is None else [1, clamp[0] + 128, clamp[1] + 128]
    arithmetic = Arithmetic.from_words([int(signed), drop, *bounds], codec)
    fmt = Format(bits, group, append, shift, signed, drop, clamp)
    assert codec.layout == (fmt.info.block_elements, fmt.info.block_bytes)
    k = max(512, codec.layout[0])
    a = np.arange(2 * k, dtype=np.int32).reshape(2, k)
    q = ((a * 7 + 3) % (1 << bits) - (1 << (bits - 1))).astype(np.int8)
    rbits = append + shift
    r = (np.arange(2 * k // group).reshape(2, -1) % (1 << rbits)).astype(np.int8)
    if signed:
        r -= 1 << (rbits - 1)
    tensor = QuantizedTensor.from_codes(q, r, fmt)
    expected = np.repeat(r.astype(np.int32), group, axis=1)
    if shift:
        expected = (q.astype(np.int32) * (1 << append) + (expected & ((1 << append) - 1))) << (expected >> append)
    else:
        expected += q.astype(np.int32) * (1 << append)
    expected = expected // (1 << drop)
    if clamp is not None:
        expected = np.clip(expected, *clamp)
    np.testing.assert_array_equal(decode_packed(codec, arithmetic, tensor.data, columns=k), expected)


@pytest.mark.parametrize("bits,h", [(2, 256), (3, 512), (4, 1024), (5, 512), (6, 512), (7, 512), (8, 512)])
def test_int_hadamard_file_reads_and_projects(tmp_path, bits, h):
    codec = Codec(bits, grouped=False)
    q = np.zeros((2, h), dtype=np.int8)
    q[0, 0], q[1, 0] = -(1 << (bits-1)), (1 << (bits-1))-1
    # Independently write the first two's-complement field of each row.
    row_bytes = h * bits // 8
    packed = b"".join(bytes([int(v) & ((1 << bits)-1)]) + bytes(row_bytes-1) for v in q[:, 0])
    tensors = [
        ("proj.weight", (2, h), codec.file_type, packed),
        ("proj.scale_in", (2, h), 30, bytes.fromhex("803f") * h + bytes.fromhex("0040") * h),
        ("proj.scale_out", (2,), 30, bytes.fromhex("803f803f")),
        ("proj.hadamard_signs", (2, h), 30, bytes.fromhex("803f") * h + bytes.fromhex("80bf") * h),
    ]
    metadata = [
        ("shifter.schema", 8, string(SCHEMA)), ("shifter.profile", 8, string(PROFILE)),
        ("shifter.required_features", 9, struct.pack("<IQ", 8, len(FEATURES)) + b"".join(map(string, FEATURES))),
        ("shifter.projection.proj.weight.rows", 9, unsigned_array([1, 1])),
        ("shifter.projection.proj.weight.hadamard_block", 4, struct.pack("<I", h)),
    ]
    file = tmp_path / "example.gguf"
    write_gguf(file, metadata, tensors)
    with Reader(file) as reader:
        np.testing.assert_array_equal(reader.decode_rows("proj.weight", 0, 2), q)
        output = reader.reference("proj.weight", np.ones(h, dtype=np.float32))
        np.testing.assert_allclose(output, [[int(q[0, 0]) * h**0.5, -2 * int(q[1, 0]) * h**0.5]],
                                   rtol=1e-6)


def test_nine_bit_integers_decode_every_value():
    codec = Codec(9, grouped=False)
    assert codec.file_type == 0x7F040009 and codec_for(0x7F040009) == codec and codec.layout == (32, 36)
    values = np.random.default_rng(9).permutation(np.arange(-256, 256))
    # Independently: one long integer, each field nine bits above the one before it.
    packed = sum((int(v) & 511) << (9 * i) for i, v in enumerate(values)).to_bytes(576, "little")
    decoded = decode_packed(codec, Arithmetic(False, 0, None), packed, columns=256)
    np.testing.assert_array_equal(decoded, values.reshape(2, 256))


def test_rejects_group_state_padding_and_arithmetic_overflow():
    codec = Codec(3, 32, 1, 0)
    arithmetic = Arithmetic.from_words([1, 0, 0, 0, 0], codec)
    with pytest.raises(ValueError, match="nonzero Shifter block padding"):
        decode_packed(codec, arithmetic, bytes(12) + b"\x02", columns=32)
    with pytest.raises(ValueError, match="exceeds the INT8 operand range"):
        Arithmetic.from_words([0, 0, 0, 0, 0], Codec(6, 8, 4, 3))
    with pytest.raises(ValueError, match="noncanonical Shifter"):
        codec_for(codec.file_type | 0x8000)


def test_mixed_shi_logical_projection(tmp_path):
    from shifter_quant import Format, QuantizedTensor

    k = 32
    metadata = [
        ("shifter.schema", 8, string(SCHEMA)), ("shifter.profile", 8, string(PROFILE)),
        ("shifter.required_features", 9, struct.pack("<IQ", 8, len(FEATURES)) + b"".join(map(string, FEATURES))),
    ]
    tensors = []
    operands = []
    parts = []
    for bits, group, append in ((2, 4, 2), (3, 2, 1), (4, 8, 4)):
        prefix = f"part{bits}"
        name = prefix + ".weight"
        parts.append(name)
        codec = Codec(bits, group, append)
        fmt = Format.shi(bits, group, append)
        clamp = fmt.as_dict()["clamp"]
        bounds = [0, 0, 0] if clamp is None else [1, clamp[0] + 128, clamp[1] + 128]
        metadata.append(("shifter.projection." + name + ".arithmetic", 9,
                         unsigned_array([1, 0, *bounds])))
        q = np.full((1, k), -(1 << (bits - 1)), dtype=np.int8)
        groups = np.full((1, k // group), -1, dtype=np.int8)
        qt = QuantizedTensor.from_codes(q, groups, fmt)
        operands.append(qt.decode_operands())
        tensors += [
            (name, q.shape, codec.file_type, qt.data.tobytes()),
            (prefix + ".scale_in", q.shape, 30, bytes.fromhex("803f") * k),
            (prefix + ".scale_out", (1,), 30, bytes.fromhex("803f")),
        ]
    metadata.append(("shifter.projection.mixed.weight.parts", 9,
                     struct.pack("<IQ", 8, len(parts)) + b"".join(map(string, parts))))
    file = tmp_path / "mixed.gguf"
    write_gguf(file, metadata, tensors)
    with Reader(file) as reader:
        np.testing.assert_array_equal(reader.decode_rows("mixed.weight", 1, 3),
                                      np.concatenate(operands[1:]))
        np.testing.assert_array_equal(reader.reference("mixed.weight", np.ones(k)),
                                      np.concatenate(operands).sum(axis=1)[None, :])
