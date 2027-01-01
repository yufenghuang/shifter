"""The CUDA and HIP modules have one block drafter in Python; the HIP one has fewer entry points."""
from types import SimpleNamespace

import numpy as np
import pytest

from shifter.recipes.shifter.qwen4_moe.cuda_block_drafter import CudaBlockDrafter, CudaDflash2Drafter

ROW = np.arange(24, dtype=np.uint32)


class HipNative:
    def take(self, sequence):
        return ROW                      # one flat row


class CudaNative:
    def __init__(self):
        self.tails, self.launched = [], []

    def take(self, sequence):
        return ROW[None]

    def set_tail(self, sequence, tail):
        self.tails.append((sequence, tail))

    def launch(self, drafts, rows, tails):
        self.launched.append(drafts)


def block(native):
    drafter = object.__new__(CudaBlockDrafter)
    drafter.native = native
    return drafter


@pytest.mark.parametrize("native", (HipNative(), CudaNative()))
def test_a_queued_draft_is_one_result_whatever_the_module_returns(native):
    drafter = block(native)
    (proposals, share, lead), = drafter.take(SimpleNamespace(index=0))
    assert proposals == list(range(7)) and len(share) == len(lead) == 7
    drafter.set_tail(SimpleNamespace(index=0), "tail")
    assert getattr(native, "tails", []) == ([(0, "tail")] if hasattr(native, "tails") else [])


def test_a_module_that_cannot_launch_leaves_the_draft_to_the_next_round():
    drafter = object.__new__(CudaDflash2Drafter)
    drafter.drafter = block(HipNative())
    sequence = SimpleNamespace(history=[1, 2], ahead=None, launched=None, ctx_end=0)
    drafter.sequences = [sequence]
    drafter.launch_ahead(0, 5)
    assert sequence.launched is None and sequence.ctx_end == 0
