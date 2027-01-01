"""Draft trees as this engine's kernels take them (native/host/window_tree.h and draft_tree.h). Their limits hold here, not in the shared code.

The shared code names a tree by the parent row of every row (`shifter.recipes.proposals.Window`). A native call gets them packed into one 32-bit word,
and a card that grows a tree itself leaves a record of `GROWN_WORDS` words.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Sequence

from .proposals import kept_nodes

ROWS = 8                    # of the widest tree: the pending token and seven guesses
NODES = ROWS - 1
GROWN_WORDS = 24


def packed(tree: Sequence[int]) -> int:
    """The word of a tree given by its rows' parents; 0 for (), a line. Bit 0 is set, and four bits a row from row 1 on hold its parent."""
    if not tree:
        return 0
    if len(tree) > ROWS:
        raise ValueError(f"these kernels verify draft trees of up to {ROWS} rows")
    return 1 | sum(parent << 4 * row for row, parent in enumerate(tree) if row)


def parents(word: int, rows: int) -> tuple[int, ...]:
    """The other way round: the parents of the first `rows` rows, () for a line."""
    return (-1, *(word >> 4 * row & 15 for row in range(1, rows))) if word else ()


def packed_trees(trees) -> dict:
    """The argument ``trees`` of a native verification, nothing where every window is a line."""
    return {"trees": [packed(tree) for tree in trees]} if trees and any(trees) else {}


@dataclass(frozen=True)
class GrownTree:
    """A tree that a card grew (native/host/draft_tree.h: Grown), as the branches of an `Offer`. Its temperature was the card's."""

    words: Sequence[int]

    def nodes(self, most: int, temperature: float = 1.0, side_depth: int | None = None):
        del temperature
        raw = [int(word) for word in self.words]
        beliefs = struct.unpack(f"{NODES}f", struct.pack(f"{NODES}I", *raw[17:17 + NODES]))
        grown = [(beliefs[n], raw[9 + n] - 1, raw[1 + n]) for n in range(min(raw[0], NODES))]
        return kept_nodes(grown, most, side_depth)
