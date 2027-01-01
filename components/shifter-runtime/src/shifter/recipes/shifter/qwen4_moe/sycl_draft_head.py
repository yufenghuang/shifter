"""The shared draft head (draft_head.py) on SYCL, for every speculation method: kernels in types/sycl/intel/kernels/draft_head.cpp.

It reads the target's output head where the verifier has it. Of its own it holds the 2-bit proxies: of the base vocabulary once, and of the
context rows of each seat.
"""
from __future__ import annotations

import numpy as np

from shifter.recipes.draft_head import describe

from .draft_head import base_vocabulary

PASS_ROWS = 32              # hidden rows of one pass
CHUNK = 512                 # candidate rows of one group of the screen
CANDIDATES = 32             # what the kernels keep of a chunk and refine


class SyclDraftHead:
    def __init__(self, weights, plan, vocabulary, seats):
        if plan.context != 1024 or plan.candidates != CANDIDATES or plan.tokens % (2 * CHUNK):
            raise ValueError("the SYCL draft head has a multiple of 1,024 base rows, 1,024 context rows and refines 32 candidates")
        self.plan, self.device = plan, weights.device
        self.ids = base_vocabulary(weights, vocabulary, plan.tokens)
        view, index = weights._view("lm_head.weight", None, None), weights._tensor_indices
        if view.first_row or not view.signs:
            raise ValueError("the SYCL draft head reads an output head stored in one piece and in a rotated basis")
        self.state = self.device.create_draft_head(index[view.weights], index[view.scales or view.weights], index[view.signs], view.columns, view.rows,
                                                   view.bits, self.ids.astype(np.uint32).tolist(), seats)
        self.static = np.zeros(vocabulary, bool)        # the tokens that need no context row
        self.static[self.ids] = True
        self.record = {**describe(plan, view.bits), "proxy_bytes": (plan.tokens + seats * plan.context) * 512}

    @staticmethod
    def device_bytes(plan, seats):
        """The proxies, gains, row maps and work rows."""
        return (plan.tokens + seats * plan.context) * (512 + 8) + PASS_ROWS * (2048 * 5 + 8 + plan.rows // CHUNK * (8 * CANDIDATES + 8)) + (64 << 10)

    def context(self, seat, table):
        """Record what changed in a seat's context rows (uint32, UNUSED for none). No pass that reads them may be running."""
        return self.device.draft_head_context(self.state, seat, table.view(np.float32))

    def place(self, number, seats, penalties=(), pending=()):
        """What pass `number` of the next submission reads from the host: the seats of its sequences, their (presence, frequency) and
        their pending tokens, which count as shown."""
        self.device.draft_head_pass(self.state, number, list(seats), [float(value) for pair in penalties for value in pair], [int(token) for token in pending])

    def run(self, number, hidden, sequences, each, keep, outs, offset=0, span=None, counts=(), counts_offset=0):
        """Record pass `number` over `each` hidden rows of each sequence: `span` rows of its `keep` best scores, then of their tokens, go to
        `outs`, one buffer a sequence or one for all."""
        self.device.draft_head_run(self.state, number, hidden, sequences, each, keep, list(outs), offset, span or each, list(counts), counts_offset)

    def best(self, hidden, seats):
        """Record pass 0 over one hidden row of each seat, submit the batch and wait: (token, its share) of each."""
        self.place(0, seats)
        return self.device.draft_head_best(self.state, hidden, len(seats))

    def close(self):
        self.state = self.device = None
