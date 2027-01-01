"""What DFlash2 adds to the shared window settings (`shifter.recipes.proposals`)."""
from __future__ import annotations

from dataclasses import dataclass

from shifter.recipes.proposals import ProposalTuning

BLOCK_ROWS = 16                    # most rows of a block: the anchor and fifteen proposals


@dataclass
class Tuning(ProposalTuning):
    causal: int = -1               # the block's attention: -1 the checkpoint's (attention.causal), 0 the whole block, 1 causal


def tuning_from(overrides, tree=True, rows=0):
    return Tuning.read(overrides, tree, rows, **({"causal": overrides["dflash2_causal"]} if "dflash2_causal" in overrides else {}))
