"""Verification windows of a SYCL program as the shared speculative execution sees them, with or without a drafter.

`VerifiedWindows` verifies tokens from anywhere, such as copies of earlier text (`shifter.runtime.lookup`), and keeps the accepted
prefix. It needs no drafter. A subclass adds one: it drafts, and hears of every token the target keeps.
"""
from __future__ import annotations

import numpy as np

from shifter.recipes.drafting import NoDrafter
from shifter.recipes.proposals import trees_of

from .sycl_sampling import BatchPlan


class VerifiedWindows:
    propose_verify_batch = None
    draft_verify = None

    def __init__(self, program, drafter=None):
        self.program = program
        self.drafter = NoDrafter() if drafter is None else drafter
        self._open = {}              # slot -> (mark, window) of the verification awaiting its commit

    # ---- verification ----

    def _verify(self, slots, ids, greedy, plans=None, trees=None):
        """``trees``: the parents of every window's rows (proposals.Window), () for a line."""
        ids = [[int(t) for t in window] for window in ids]
        for slot, window in zip(slots, ids, strict=True):
            if slot in self._open:
                raise RuntimeError("previous verification of this sequence is still open")
            self._open[slot] = (self.program.mark(slot), window)
        try:
            # Whole windows, as many sequences as one pass takes. A window wider than that runs alone.
            width, fit = len(ids[0]), getattr(self.program, "group_lanes", None)
            lanes = fit(width) if fit is not None else max(1, getattr(self.program, "group_limit", 8) // width)
            def extra(i):
                return {**({} if plans is None else {"device_sample": BatchPlan(plans[i:i + lanes])}), **({"trees": trees[i:i + lanes]} if trees else {})}

            parts = [self.program.verify_windows_scored(list(slots[i:i + lanes]), ids[i:i + lanes], greedy=greedy, **extra(i))
                     for i in range(0, len(slots), lanes)]
            if plans is not None:
                return [candidates for part in parts for candidates in part]
            if len(parts) == 1:
                return parts[0]
            if greedy:
                return [int(w) for part in parts for w in part]
            return np.concatenate([np.asarray(part, np.float32) for part in parts])
        except BaseException:
            for slot in slots:
                self._open.pop(slot, None)
            raise

    def verify_batch(self, slots, ids, trees=None):
        values = self._verify(slots, ids, False, trees=trees)
        return np.asarray(values, np.float32), None

    def verify(self, slot, ids, tree=()):
        return self.verify_batch([slot], [ids], [tree] if tree else None)

    def propose_verify_greedy_batch(self, slots, pending, count, drafts=None):
        drafts = self.draft_batch(slots, pending, count) if drafts is None else drafts
        width = len(drafts[0]) + 1
        ids = [[int(token), *draft] for token, draft in zip(pending, drafts, strict=True)]
        winners = [int(w) for w in self._verify(slots, ids, True, **trees_of(drafts))]
        return drafts, [tuple(winners[i * width:(i + 1) * width]) for i in range(len(slots))]

    # ---- commit ----

    def commit_batch(self, slots, counts, paths=None):
        """``paths``: of each window that is a draft tree, the rows that stay (`SpeculativeProposal.path`); None: its first ``counts``."""
        program, items, moved = self.program, [], []
        for slot, count, path in zip(slots, counts, paths or [None] * len(slots), strict=True):
            mark, window = self._open.pop(slot)
            path = tuple(path or ())[:count]
            if path == tuple(range(count)):
                path = ()
            if path:                    # its rows go to the positions of the text before anything reads those
                moved.append((mark.start, path, slot))
                window = [window[row] for row in path] + [None] * (len(window) - count)
            items.append((slot, mark, window, count, path))
        if moved:
            program.keep_paths(moved)
        for slot, mark, window, count, path in items:
            if count < len(window):
                # The device restore rides at the head of the next step (the drafter's own work runs meanwhile).
                program.defer_restore(count, mark.start + count, slot, path)
                program.rewind(mark, window, count, slot)
        for slot, _, window, count, _ in items:
            if count:
                self.drafter.commit(slot, window[:count])

    def commit(self, slot, count, path=None):
        self.commit_batch([slot], [count], *([[path]] if path else []))

    def abort(self, slot):
        if slot in self._open:
            self.commit_batch([slot], [0])

    # ---- sequence events ----

    def processed(self, slot, tokens, start):
        self.drafter.extend(slot, [int(t) for t in tokens], int(start))

    def reset_slot(self, slot):
        self._open.pop(slot, None)
        self.drafter.reset(slot)

    def save(self, slot):
        return self.drafter.save(slot)

    def resume(self, slot, state):
        self.drafter.resume(slot, state)

    def close(self):
        self.drafter.close()
