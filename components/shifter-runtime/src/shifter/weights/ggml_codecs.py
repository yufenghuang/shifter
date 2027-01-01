"""Canonical packed weights for GGUF SQ, SHI, and signed INT projections."""

from dataclasses import dataclass

import numpy as np


# Private file IDs. The low 12 bits carry the canonical packed block geometry.
_GROUPED = 0x7F030000
_INT = 0x7F040000


@dataclass(frozen=True)
class Codec:
    bits: int
    group: int = 1
    append: int = 0
    shift: int = 0
    grouped: bool = True

    def __post_init__(self):
        if any(type(x) is not int for x in (self.bits, self.group, self.append, self.shift)):
            raise ValueError("packed codec geometry requires integers")
        if self.grouped:
            if (not 2 <= self.bits <= 6 or not 1 <= self.group <= 4096
                    or self.group & (self.group - 1) or not 0 <= self.append <= 4
                    or not 0 <= self.shift <= 3):
                raise ValueError("unsupported SQ or SHI block geometry")
        elif not (2 <= self.bits <= 9 and (self.group, self.append, self.shift) == (1, 0, 0)):
            raise ValueError("unsupported INT block geometry")

    @property
    def file_type(self):
        if not self.grouped:
            return _INT | self.bits
        return (_GROUPED | self.bits | ((self.group.bit_length() - 1) << 3)
                | (self.append << 7) | (self.shift << 10))

    @property
    def layout(self):
        if not self.grouped and self.bits == 8:
            return 1, 1
        elements = max(32, self.group)
        state_bits = elements // self.group * (self.append + self.shift)
        return elements, elements * self.bits // 8 + (state_bits + 7) // 8


def codec_for(file_type):
    """Resolve one private type ID, or return None for types owned elsewhere."""
    if file_type & 0xFFFF0000 == _GROUPED:
        codec = Codec(file_type & 7, 1 << ((file_type >> 3) & 15),
                      (file_type >> 7) & 7, (file_type >> 10) & 3)
    elif file_type & 0xFFFF0000 == _INT:
        codec = Codec(file_type & 15, grouped=False)
    else:
        return None
    if codec.file_type != file_type:
        raise ValueError(f"noncanonical Shifter codec type ID {file_type:#x}")
    return codec


@dataclass(frozen=True)
class Arithmetic:
    signed: bool
    drop_lsb_bits: int
    clamp: tuple[int, int] | None

    @classmethod
    def from_words(cls, words, codec):
        """Parse a UINT32[5] vector with explicit signedness, floor, and clamp."""
        if (not isinstance(words, list) or len(words) != 5
                or any(type(v) is not int for v in words)):
            raise ValueError("invalid Shifter reconstruction metadata")
        signed, drop, saturate, lo, hi = words
        if (signed not in (0, 1) or not 0 <= drop <= 24 or saturate not in (0, 1)
                or (signed and (not codec.append or codec.shift))
                or (saturate and not 0 <= lo < hi <= 255)
                or (not saturate and (lo or hi))):
            raise ValueError("invalid Shifter reconstruction parameters")
        arithmetic = cls(bool(signed), drop, (lo - 128, hi - 128) if saturate else None)
        qmin = -(1 << (codec.bits - 1))
        qmax = -qmin - 1
        rbits = codec.append + codec.shift
        rmin = -(1 << (rbits - 1)) if signed else 0
        rmax = -rmin - 1 if signed else (1 << rbits) - 1
        for q in (qmin, qmax):
            values = arithmetic.apply(codec, q, np.arange(rmin, rmax + 1, dtype=np.int32))
            limit = 1 << max(codec.bits - 1, 7)
            if np.any((values < -limit) | (values >= limit)):
                raise ValueError(f"Shifter reconstruction exceeds the INT{max(codec.bits, 8)} operand range")
        return arithmetic

    def apply(self, codec, base, state):
        radix = 1 << codec.append
        if codec.shift:
            values = (base * radix + (state & (radix - 1))) * (1 << (state >> codec.append))
        else:
            values = base * radix + state
        values = values >> self.drop_lsb_bits
        return values if self.clamp is None else np.clip(values, *self.clamp)


def _unpack(data, count, bits):
    fields = np.arange(count, dtype=np.int32) * bits
    indices, shifts = fields // 8, fields % 8
    values = data[..., indices].astype(np.int32) >> shifts
    spans = shifts + bits > 8
    values[..., spans] |= data[..., indices[spans] + 1].astype(np.int32) << (8 - shifts[spans])
    return values & ((1 << bits) - 1)


def decode_packed(codec, arithmetic, packed, *, columns):
    """Reference decode for one or more complete rows, including block padding checks. INT8, or INT16 for 9-bit codes."""
    elements, step = codec.layout
    size = len(packed)
    if columns <= 0 or columns % elements or size == 0 or size % (columns // elements * step):
        raise ValueError("packed payload does not contain complete Shifter rows")
    blocks = np.frombuffer(packed, np.uint8).reshape(-1, step)
    if not codec.grouped and codec.bits == 8:
        return blocks.view(np.int8).reshape(-1, columns)
    base_bytes = elements * codec.bits // 8
    sign = 1 << (codec.bits - 1)
    base = (_unpack(blocks[..., :base_bytes], elements, codec.bits) ^ sign) - sign
    state_bits = codec.append + codec.shift
    state = 0
    if state_bits:
        groups = elements // codec.group
        tail = blocks[..., base_bytes:]
        used = groups * state_bits % 8
        if used and np.any(tail[..., -1] >> used):
            raise ValueError("nonzero Shifter block padding")
        state = _unpack(tail, groups, state_bits)
        if arithmetic.signed:
            sign = 1 << (state_bits - 1)
            state = (state ^ sign) - sign
        state = np.repeat(state, codec.group, axis=-1)
    return arithmetic.apply(codec, base, state).astype(np.int8 if codec.bits <= 8 else np.int16).reshape(-1, columns)


def bf16_bits(values):
    """FP32 to BF16 words, to nearest even."""
    words = np.ascontiguousarray(values, np.float32).view(np.uint32)
    return ((words + np.uint32(0x7FFF) + ((words >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_values(words):
    return (np.asarray(words).astype(np.uint32) << 16).view(np.float32)
