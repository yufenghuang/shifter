"""An LM head whose vocabulary rows are split across participants.

Each participant owns one contiguous row range and scores it from the same final hidden state.
Reductions happen over global token ids, so any split gives the answer one head would give:
penalties apply before the maximum is taken, and equal scores go to the lower token id. "One head"
means one with the participants' precision: a CUDA stage that scores the whole vocabulary rounds to
BF16 and may see a tie, and take the lower id, where the FP32 scores of a split still differ.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from fractions import Fraction

import numpy as np


def partition_rows(setting, stops, vocabulary, align=16):
    """Rows per participant, in participant order.

    ``setting`` is "even", "layers" (proportional to the layers each participant's stage holds,
    from ``stops``), a list of relative weights, or {"rows": [...]} with exact counts. A zero
    weight gives no rows; every range is a multiple of ``align`` rows.
    """
    participants = len(stops)
    if participants < 1 or align < 1 or vocabulary <= 0 or vocabulary % align:
        raise ValueError("invalid vocabulary or head participants")
    if isinstance(setting, dict):
        rows = setting.get("rows")
        if (set(setting) != {"rows"} or not isinstance(rows, list) or len(rows) != participants
                or any(type(n) is not int or n < 0 or n % align for n in rows) or sum(rows) != vocabulary):
            raise ValueError(f"explicit head rows need one multiple of {align} per participant, summing to {vocabulary}")
        return tuple(rows)
    if setting == "even":
        weights = [1] * participants
    elif setting == "layers":
        weights = [b - a for a, b in zip([0, *stops], stops)]
    elif isinstance(setting, list) and len(setting) == participants:
        weights = [Fraction(str(w)) for w in setting]
    else:
        raise ValueError("head_rows needs one weight per stage")
    total = sum(weights)
    if not total or any(w < 0 for w in weights):
        raise ValueError("invalid vocabulary or head weights")
    # Cumulative rounding preserves zero weights and covers the entire vocabulary.
    counts, cumulative, previous = [], 0, 0
    for weight in weights:
        cumulative += weight
        stop = align * ((2 * cumulative * (vocabulary // align) + total) // (2 * total))
        if weight and stop == previous:
            raise ValueError(f"positive head weight too small for one {align}-row block")
        counts.append(stop - previous)
        previous = stop
    return tuple(counts)


class DistributedHead:
    """Reductions over the ranges of a partition. ``scorers[i](hidden, first, stop)`` returns the
    float scores of rows [first, stop), shaped (tokens, stop - first); it runs participant i's own
    kernel and is never called for an empty range.

    :meth:`winner` runs the participants at the same time, each on its own thread. ``winners[i](hidden,
    first, stop)`` may return participant i's best ``(score, id)`` without reading its scores back.
    Participant ``local`` (the last one by default) runs on the calling thread, inside its own step."""

    def __init__(self, counts, scorers, winners=None, local=None):
        winners = winners or [None] * len(scorers)
        self.scored = [0] * len(counts)         # rows each participant has scored in :meth:`winner`
        self._index = [index for index, rows in enumerate(counts) if rows]
        if not len(counts) == len(scorers) == len(winners):
            raise ValueError("one scorer per participant")
        self.parts, self._winners, self._local, first = [], [], -1, 0
        for index, (rows, scorer, winner) in enumerate(zip(counts, scorers, winners)):
            if rows:
                if index == local:
                    self._local = len(self.parts)
                self.parts.append((first, first + rows, scorer))
                self._winners.append(winner or self._best_of(scorer))
            first += rows
        self.vocabulary = first
        self._pool = ThreadPoolExecutor(len(self.parts) - 1, thread_name_prefix="head") if len(self.parts) > 1 else None

    @staticmethod
    def _best_of(scorer):
        def best(hidden, first, stop):
            scores = np.asarray(scorer(hidden, first, stop), dtype=np.float32).reshape(-1)
            index = int(np.argmax(scores))
            return float(scores[index]), first + index
        return best

    def winner(self, hidden) -> int:
        """The best token of one row."""
        calls = [(best, hidden, first, stop) for best, (first, stop, _) in zip(self._winners, self.parts)]
        best, *arguments = calls.pop(self._local)
        remote = [self._pool.submit(*call) for call in calls]
        try:
            local = best(*arguments)
        finally:
            wait(remote)        # nobody may still use the row or a stage's buffers after an error
        found = [*(task.result() for task in remote), local]
        for index in self._index:
            self.scored[index] += 1
        if any(score != score for score, _ in found):
            raise RuntimeError("the head scores are not numbers")
        return max(found, key=lambda item: (item[0], -item[1]))[1]

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)

    def _scores(self, hidden):
        for first, stop, scorer in self.parts:
            values = np.asarray(scorer(hidden, first, stop), dtype=np.float32)
            if values.ndim != 2 or values.shape[1] != stop - first:
                raise ValueError(f"head rows {first}:{stop} returned shape {values.shape}")
            yield first, stop, values

    def full(self, hidden):
        return np.concatenate([values for _, _, values in self._scores(hidden)], axis=1)

    def rows(self, hidden, selected):
        """Full score rows of the selected tokens only."""
        return self.full(np.asarray(hidden)[list(selected)])

    def top(self, hidden, k, adjust=None):
        """The k best (ids, scores) per token, best first. ``adjust(values, first, stop)`` applies
        penalties or masks to one range and returns the new values."""
        if not 0 < k <= self.vocabulary:
            raise ValueError("invalid candidate count")
        ids, scores = [], []
        for first, stop, values in self._scores(hidden):
            if adjust is not None:
                values = adjust(values.copy(), first, stop)
            keep = min(k, stop - first)
            # A stable sort of the negated scores keeps the lower id first among equals.
            order = np.argsort(-values, axis=1, kind="stable")[:, :keep]
            ids.append(order + first)
            scores.append(np.take_along_axis(values, order, axis=1))
        ids, scores = np.concatenate(ids, axis=1), np.concatenate(scores, axis=1)
        order = np.argsort(-scores, axis=1, kind="stable")[:, :k]      # ranges are in id order
        return np.take_along_axis(ids, order, axis=1), np.take_along_axis(scores, order, axis=1)

    def greedy(self, hidden, adjust=None):
        return self.top(hidden, 1, adjust)[0][:, 0]
