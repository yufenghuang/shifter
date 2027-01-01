"""The DFlash2 drafter of a Radiance container (RAD1), for the experimental HIP baseline only (dev_overrides.dflash2_container).

Its matrices are INT8 in a Hadamard basis of 128 columns, with a BF16 scale for every 128 columns; its draft head has two bits with an
FP16 scale and a zero for every 128 columns; its selector and convolutions are BF16. kernels/hip/pass/drafter-i8.hip runs them with one
activation scale for every 128 columns, as the experiment did. The published drafter files keep one scale a row and do not come here.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import struct

import numpy as np

LAYERS = 5
_DTYPES = {1: "<f4", 2: "<f2", 3: "<u2", 8: "i1", 9: "u1", 20: "u1"}        # 20: two-bit codes, four in a byte


class Container:
    """The `dflash.*` tensors of a container by name: planes in file order, read on demand."""

    def __init__(self, path):
        self._path = path
        with open(path, "rb") as file:
            head = file.read(240)
            if head[:4] != b"RAD1":
                raise ValueError(f"{path} is not a RAD1 container")
            table = struct.unpack_from("<16Q", head, 8)[6:]
            strings, tensors, planes, encodings = (self._read(file, *table[i:i + 2], size) for i, size in ((0, 1), (4, 136), (6, 16), (8, 568)))
        text = lambda at: strings[at:strings.index(b"\0", at)].decode()
        self._tensors = {}
        for at in range(0, len(tensors), 136):
            name, _, _, encoding, rank, *rest = struct.unpack_from("<3Q2I6q3iI5Q", tensors, at)
            if not (name := text(name)).startswith("dflash."):
                continue
            code = encodings[encoding * 568:][:568]
            count, first = rest[9], rest[10]
            self._tensors[name.removeprefix("dflash.")] = rest[:rank], code[24:48].split(b"\0")[0].decode(), [
                (struct.unpack_from("<I", code, 80 + k * 64)[0], *struct.unpack_from("<2Q", planes, (first + k) * 16)) for k in range(count)]
        if "fc.weight" not in self._tensors:
            raise ValueError(f"{path} holds no DFlash2 drafter")

    @staticmethod
    def _read(file, offset, count, size):
        file.seek(offset)
        return file.read(count * size)

    def planes(self, name):
        """(shape, transform, arrays of the planes, each with the tensor's rows)."""
        shape, transform, planes = self._tensors[name]
        arrays = [np.fromfile(self._path, _DTYPES[dtype], size // np.dtype(_DTYPES[dtype]).itemsize, offset=offset) for dtype, offset, size in planes]
        return shape, transform, arrays

    def bf16(self, name):
        shape, _, (values,) = self.planes(name)
        return values.reshape(shape)

    def f32(self, name):
        return (self.bf16(name).astype("<u4") << 16).view("<f4")


def _int8(container, name):
    """(codes, scales) of a rotated matrix in the order of the K-parallel INT8 kernels: tiles of 16 rows by 64 columns, 32 bytes a lane;
    the scales of 16 rows for every 128 columns."""
    (rows, k), transform, (codes, scales) = container.planes(name)
    if transform != "fwht128" or codes.dtype != np.int8 or scales.size != rows * k // 128 or rows % 16 or k % 128:
        raise ValueError(f"{name} is not INT8 with a scale for every 128 rotated columns")
    tiles = codes.reshape(rows // 16, 16, k // 64, 4, 2, 8).transpose(0, 2, 4, 1, 3, 5)      # [tile][span][half][row][fragment][8]
    return np.ascontiguousarray(tiles), np.ascontiguousarray(scales.reshape(rows // 16, 16, k // 128).transpose(0, 2, 1))


def _draft_head(container):
    """The two-bit head as r4d_gemm_w2a8.h reads it: a word interleaves four bytes of a row; FP16 scale and -1024 - zero together."""
    (rows, k), transform, (codes, scales, zeros) = container.planes("draft_head.weight")
    if transform or rows % 16 or k % 128 or codes.size != rows * k // 4:
        raise ValueError("the draft head is not two bits with a scale for every 128 columns")
    spread = np.zeros(256, np.uint32)
    for i in range(4):
        spread |= (np.arange(256, dtype=np.uint32) >> 2 * i & 3) << 8 * i
    out = np.empty((rows // 16, k // 128, 2, 16, 4), np.uint32)

    def tile(start):
        lanes = codes.reshape(rows, k // 128, 4, 4, 2)[start * 16:(start + 1024) * 16]       # byte 8 a + 2 b + c: word a, slot b, half c
        word = np.bitwise_or.reduce([spread[lanes[:, :, :, slot]] << 2 * slot for slot in range(4)])            # [row][group][a][c]
        out[start:start + 1024] = word.reshape(-1, 16, k // 128, 4, 2).transpose(0, 2, 4, 1, 3)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(tile, range(0, rows // 16, 1024)))
    zero = (-1024.0 - zeros.astype("<f4")).astype("<f2").view("<u2").astype(np.uint32)
    pair = scales.view("<u2").astype(np.uint32) | zero << 16
    return out, np.ascontiguousarray(pair.reshape(rows // 16, 16, k // 128).transpose(0, 2, 1))


def pack_weights(path, mask_row):
    """(weight bytes, offsets by name) for the native drafter's `grouped` form."""
    container = Container(path)
    parts = []

    def matrix(name, *tensors):
        codes, scales = zip(*(_int8(container, tensor) for tensor in tensors))
        parts.extend(((name, np.concatenate(codes)), (name + "_scale", np.concatenate(scales))))
    matrix("fc", "fc.weight")
    parts += [("gate", container.bf16("sel_proj.weight")), ("predecessor", container.bf16("sel_pred")), ("successor", container.bf16("sel_succ")),
              ("hidden_norm", container.f32("hidden_norm.weight")), ("final_norm", container.f32("norm.weight")),
              ("mask_row", np.asarray(mask_row, np.uint16))]
    for i in range(LAYERS):
        block = f"blk.{i}."
        matrix(f"{i}.qkv", *(block + f"attn_{kind}.weight" for kind in "qkv"))
        matrix(f"{i}.out", block + "attn_output.weight")
        matrix(f"{i}.gate_up", block + "ffn_gate_up.weight")
        matrix(f"{i}.down", block + "ffn_down.weight")
        # The first norm belongs to the kernel that begins the stream, which reads BF16.
        parts += [(f"{i}.input_norm", (container.f32 if i else container.bf16)(block + "attn_norm.weight")),
                  (f"{i}.post_norm", container.f32(block + "ffn_norm.weight")),
                  (f"{i}.q_norm", container.f32(block + "attn_q_norm.weight")), (f"{i}.k_norm", container.f32(block + "attn_k_norm.weight")),
                  (f"{i}.attention_base", container.bf16(block + "attn_conv_base")), (f"{i}.mlp_base", container.bf16(block + "ffn_conv_base")),
                  (f"{i}.attention_dyn", container.bf16(block + "attn_conv_proj.weight")), (f"{i}.mlp_dyn", container.bf16(block + "ffn_conv_proj.weight"))]
    codes, scales = _draft_head(container)
    parts += [("draft_head", codes), ("draft_head_scale", scales)]
    offsets, size = {}, 0
    for name, array in parts:
        offsets[name] = size
        size = (size + array.nbytes + 255) // 256 * 256
    weights = np.zeros(size, np.uint8)
    for name, array in parts:
        weights[offsets[name]:offsets[name] + array.nbytes] = np.ascontiguousarray(array).reshape(-1).view(np.uint8)
    offsets["context_kv"] = offsets["0.qkv"]             # not read: the context takes k and v of every layer's matrix
    return weights, offsets


def device_bytes(path):
    """Device bytes of the weights, from the container's directory."""
    return sum((size + 255) // 256 * 256 for _, _, planes in Container(path)._tensors.values() for _, _, size in planes) + (8 << 20)
