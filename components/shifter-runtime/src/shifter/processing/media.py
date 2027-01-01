"""Encoded images inside a prompt: which cells they fill, with what rows, and at what positions."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np


@dataclass(frozen=True)
class MediaSpan:
    start: int                      # first prompt cell
    rows: np.ndarray                # BF16 bits, uint16 [cells, width]
    digest: str

    @property
    def end(self):
        return self.start + self.rows.shape[0]


@dataclass(frozen=True)
class PromptMedia:
    """The images of one request, indexed by absolute prompt cell and never changed.

    It travels beside the prompt's tokens. A prefill chunk asks for its own cells, so chunking, batching and the reuse of a
    slot need no state of their own. `positions` holds the rotary position of every prompt cell on each axis. A cell past
    the prompt has its own index on every axis: a recipe shifts the prompt's positions so that this holds (relative
    positions are all a rotary embedding sees), and generation, drafting and verification stay those of a text prompt.
    """
    spans: tuple[MediaSpan, ...]
    positions: np.ndarray           # int32 [prompt cells, axes]
    shift: int                      # position of cell 0: differs from a text prompt's, so their states cannot be shared

    def __post_init__(self):
        end = 0
        for span in self.spans:
            if span.start < end or span.rows.dtype != np.uint16 or span.rows.ndim != 2:
                raise ValueError("media spans must be ordered, disjoint BF16 rows")
            end = span.end
        if end > len(self.positions):
            raise ValueError("a media span passes the end of the prompt")

    def touches(self, first, last):
        """Whether prompt cells [first, last) differ from text: a media row, or a position other than the cell's index."""
        last = min(last, len(self.positions))
        return first < last and bool((self.positions[first:last] != np.arange(first, last)[:, None]).any()
                                     or any(span.start < last and first < span.end for span in self.spans))

    def rows_in(self, first, last):
        """(offset in the chunk, rows) of every span's part in cells [first, last)."""
        for span in self.spans:
            low, high = max(first, span.start), min(last, span.end)
            if low < high:
                yield low - first, span.rows[low - span.start:high - span.start]

    def positions_in(self, first, last):
        """int32 [last - first, axes]. Cells outside the prompt have their own index."""
        result = np.repeat(np.arange(first, last, dtype=np.int32)[:, None], self.positions.shape[1], axis=1)
        low, high = max(first, 0), min(last, len(self.positions))
        if low < high:
            result[low - first:high - first] = self.positions[low:high]
        return result

    def cache_tokens(self, tokens):
        """The prompt as a prefix cache must see it: an image's cells carry the image's identity, not the pad token."""
        tokens = list(tokens)
        for span in self.spans:
            seed = int.from_bytes(hashlib.sha256(span.digest.encode()).digest()[:7], "little") | 1 << 60
            tokens[span.start:span.end] = [seed] * (span.end - span.start)
        return tuple(tokens)

    @property
    def input_identity(self):
        return f"media+{self.shift}"
