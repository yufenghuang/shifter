"""Registry of private native-cache tensor numeric formats."""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from types import MappingProxyType
from typing import TypeAlias


@dataclass(frozen=True, slots=True)
class DirectFormat:
    """One fixed-width word per logical tensor element."""

    name: str
    word_bytes: int


@dataclass(frozen=True, slots=True)
class PquantChannelFormat:
    """Existing integer codes with exact BF16 input/output channel scales."""
    name: str
    bits: int
    correction_group: int = 0
    correction_bits: int = 0
    rotation: bool = False


PQ_INT4 = PquantChannelFormat("pq_int4_g4_int2_h512_bf16", 4, 4, 2, True)
PQ_INT8 = PquantChannelFormat("pq_int8_channel_bf16", 8)
PQ_WIDE4 = PquantChannelFormat("pq_int4_g8_int4_bf16",4,8,4)
PQ_SHIFT4 = PquantChannelFormat("pq_int4_g8_int2_bf16", 4, 8, 2)
PQ_SHIFT5 = PquantChannelFormat("pq_int5_g8_int2_bf16", 5, 8, 2)
PQ_SHIFT6 = PquantChannelFormat("pq_int6_g8_int2_bf16", 6, 8, 2)


PQ_APPEND4 = PquantChannelFormat("pq_int4_g8_a1s1_bf16", 4, 8, 2)
PQ_APPEND5 = PquantChannelFormat("pq_int5_g8_a1s1_bf16", 5, 8, 2)
PQ_APPEND6 = PquantChannelFormat("pq_int6_g8_a1s1_bf16", 6, 8, 2)

PQ_APPEND16_4 = PquantChannelFormat("pq_int4_g16_a2s2_msb_bf16",4,16,4)
PQ_APPEND16_5 = PquantChannelFormat("pq_int5_g16_a2s2_msb_bf16",5,16,4)

NumericFormat: TypeAlias = DirectFormat | PquantChannelFormat


BF16 = DirectFormat("bf16", 2)
FP32 = DirectFormat("fp32", 4)
INT32 = DirectFormat("int32", 4)


DIRECT_FORMATS = MappingProxyType({item.name: item for item in (BF16, FP32, INT32)})
NUMERIC_FORMATS = MappingProxyType(
    {
        PQ_INT4.name: PQ_INT4,
        PQ_INT8.name: PQ_INT8,
        PQ_WIDE4.name: PQ_WIDE4,
        PQ_SHIFT4.name: PQ_SHIFT4,
        PQ_SHIFT5.name: PQ_SHIFT5,
        PQ_SHIFT6.name: PQ_SHIFT6,
        PQ_APPEND4.name: PQ_APPEND4,
        PQ_APPEND5.name: PQ_APPEND5,
        PQ_APPEND6.name: PQ_APPEND6,
        PQ_APPEND16_4.name: PQ_APPEND16_4,
        PQ_APPEND16_5.name: PQ_APPEND16_5,

        **DIRECT_FORMATS,
    }
)


def valid_positive_fp32_word(word: int) -> bool:
    """Return whether an IEEE binary32 word represents a finite positive value."""

    if type(word) is not int or not 0 <= word <= 0xFFFFFFFF:
        return False
    value = struct.unpack("<f", struct.pack("<I", word))[0]
    return math.isfinite(value) and value > 0.0


def get_format(name: str) -> NumericFormat:
    """Return the registered format named *name*."""

    if name.startswith("shq_"):
        from .library import numeric_format
        return numeric_format(name)
    try:
        return NUMERIC_FORMATS[name]
    except KeyError:
        raise ValueError(f"unknown numeric format: {name!r}") from None


__all__ = [
    "BF16",
    "FP32",
    "INT32",
    "DIRECT_FORMATS",
    "NUMERIC_FORMATS",
    "DirectFormat",
    "NumericFormat",
    "get_format",
    "valid_positive_fp32_word",
]
