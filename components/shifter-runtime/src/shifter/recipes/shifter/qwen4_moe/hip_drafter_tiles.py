"""The matrices of a DFlash2 drafter as kernels/hip/pass/drafter.hip reads them: tiles of 16 rows by 512 columns in the fragment order
of the gfx12 matrix cores. Lane l has row l % 16 and, of every sixteen columns, the eight from l // 16 * 8."""
from __future__ import annotations

import numpy as np

_LANE = np.arange(32)[:, None]
_PICK = ((_LANE & 15) * 16 + (_LANE >> 4) * 8 + np.arange(8)).ravel()


def _fragments(matrix):
    """[rows][K] -> [rows / 16][K / 512][32 fragments of 16 columns][32 lanes][8]."""
    rows, k = matrix.shape
    if rows % 16 or k % 512:
        raise ValueError(f"a drafter matrix of {rows} by {k} has no whole tiles of 16 by 512")
    tiles = matrix.reshape(rows // 16, 16, k // 16, 16).transpose(0, 2, 1, 3).reshape(rows // 16, k // 16, 256)
    return np.take(tiles, _PICK, axis=2).reshape(rows // 16, k // 512, 32, 32, 8)


def bf16(bits):
    return _fragments(bits)


def int8(codes):
    tiles = _fragments(codes)                                               # a load of 16 bytes: two fragments
    blocks, spans = tiles.shape[:2]
    return tiles.reshape(blocks, spans, 16, 2, 32, 8).transpose(0, 1, 2, 4, 3, 5)


def sq4(codes):
    """(tiles with their group states, an empty plane that marks SQ4), or None if some code is not one that SQ4 has.

    A group of four columns has one state: its codes are (2 base + append) << shift with state = append + 2 shift."""
    rows, k = codes.shape
    groups = codes.reshape(rows, k // 4, 4)
    low = groups & 3
    plain = ((groups >= -16) & (groups <= 15)).all(2) & ((low & 1) == (low[..., :1] & 1)).all(2)
    states = np.where(plain, low[..., 0] & 1, 2 + (low[..., 0] >> 1)).astype(np.uint8)
    append, shift = (states & 1)[..., None].astype(np.int8), (states >> 1)[..., None].astype(np.int8)
    bases = ((groups >> shift) - append) >> 1
    if (bases < -8).any() or (bases > 7).any() or not np.array_equal((bases * 2 + append) << shift, groups):
        return None
    nibbles = _fragments(bases.reshape(rows, k)).view(np.uint8) & 15        # [blocks][spans][32][32 lanes][8]
    blocks, spans = nibbles.shape[:2]
    pairs = (nibbles[..., 0::2] | nibbles[..., 1::2] << 4).reshape(blocks, spans, 8, 4, 32, 4).transpose(0, 1, 2, 4, 3, 5)
    # a lane's two groups of every fragment, eight fragments a word, four words a tile
    each = _fragments(np.repeat(states, 4, axis=1))[..., [0, 4]].astype(np.uint32)      # [blocks][spans][32][32 lanes][2]
    each = each.reshape(blocks, spans, 4, 8, 32, 2)
    bits = (np.arange(8)[:, None, None] * 4 + np.arange(2) * 2).astype(np.uint32)
    words = np.bitwise_or.reduce(np.bitwise_or.reduce(each << bits, axis=5), axis=3)    # [blocks][spans][4][32 lanes]
    words = words.transpose(0, 1, 3, 2).astype("<u4")
    tiles = np.concatenate([pairs.reshape(blocks, spans, 4096), np.ascontiguousarray(words).view(np.uint8).reshape(blocks, spans, 512)], axis=2)
    return tiles, np.zeros(1, np.uint8)
