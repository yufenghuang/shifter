"""DFlash2 for several sequences on one card (R9700 or B70): the SYCL program verifies, the shared multi-slot block drafter drafts.

The drafter is the staged pair's (`StagedDflash2Drafter`), on the target's own device: each slot's taps are recorded by
the program straight into that slot's ring (`SyclProgram.enable_slot_taps`), so no host copy precedes a draft. The
batched speculative execution (`recipes.speculation.BatchedSpeculation`) drives `BatchedDflash2Program` as its program.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from shifter.recipes.proposals import measured_width, trees_of

from .staged.dflash2 import StagedDflash2Drafter, _Target
from .sycl_dflash2 import BlockDrafter, MASK_TOKEN
from .sycl_sampling import DeviceSampler
from .sycl_speculation import ROUND_COSTS
from .windows import VerifiedWindows


class SyclDflash2Drafter(StagedDflash2Drafter):
    """The multi-slot block drafter with the SYCL target as its host: taps arrive on the device, proposals go back
    through the return value only."""

    concurrent = False               # shares the target's device and queue

    def __init__(self, program, slots, depth, draft_model, tuning=None, head_rows=None):
        external = program.external_verification("dflash2")
        self._configure(depth, tuning, round_ms=external.drafted_costs(depth + 1) if external else None, verifier=program)
        self.program, self.host = program, None
        rings = [program.enable_slot_taps(slot) for slot in range(slots)]
        target = _Target(program, rings[0])
        self._embedding = None
        kwargs = {} if head_rows is None else {"head_rows": head_rows}
        self.drafter = BlockDrafter(target, draft_model, self._embedding_row(target, MASK_TOKEN), causal=self.tuning.causal, seats=slots,
                                    temperature=self.tuning.grown_at, **kwargs)
        self.record = self.drafter.record
        self.target = target
        self.sequences = self._seats(map(self.drafter.new_state, rings))
        self.share(measured_width(replace(ROUND_COSTS["dflash2"], pass_rows=program.group_limit), program.measured))

    def _sync(self, slot, sequence, hist):
        sequence.synced = hist       # the program wrote the rows into the slot's ring itself

    def close(self):
        if self.drafter is not None:
            for sequence in self.sequences:
                sequence.state.close()
            self.drafter.close()
            self.drafter = None
        self.program.disable_taps()


class BatchedDflash2Program(VerifiedWindows):
    """The SYCL program with the multi-slot drafter."""

    def __init__(self, program, drafter):
        super().__init__(program, drafter)
        self._samplers = {}          # slot -> DeviceSampler (penalty counts of the sequence)

    # ---- drafts ----

    def draft_batch(self, slots, pending, count):
        return self.drafter.draft_batch(list(slots), [int(t) for t in pending], int(count))

    def draft(self, slot, pending, count):
        return self.draft_batch([slot], [pending], count)[0]

    # ---- sampled windows ----

    def propose_verify_sampled_batch(self, slots, pending, count, penalties, drafts=None):
        """Sampled windows: the device keeps each row's 32 best penalized scores (`sycl_sampling.py`), one counts
        table per sequence; returns the drafts and every sequence's `CandidateScores`."""
        drafts = self.draft_batch(slots, pending, count) if drafts is None else drafts
        ids = [[int(token), *draft] for token, draft in zip(pending, drafts, strict=True)]
        plans = []
        for slot, window, (presence, frequency), draft in zip(slots, ids, penalties, drafts, strict=True):
            sampler = self._samplers.get(slot)
            if sampler is None:
                sampler = self._samplers[slot] = DeviceSampler(self.program)
            plans.append(sampler.plan(self.drafter.sequences[slot].history, window, presence, frequency,
                                      getattr(draft, "tree", ())))
        try:
            return drafts, self._verify(slots, ids, False, plans, **trees_of(drafts))
        except BaseException:
            for slot in slots:
                if slot in self._samplers:
                    self._samplers[slot].invalidate()
            raise

    def reset_slot(self, slot):
        if slot in self._samplers:
            self._samplers[slot].invalidate()
        super().reset_slot(slot)
