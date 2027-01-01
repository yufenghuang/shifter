"""The rows that a card leaves out of a window it queued itself (WindowPolicy.row_worth), and the widths that a profile asks for instead."""
import struct
from types import SimpleNamespace as Fake

import pytest

from shifter.recipes.shifter.qwen4_moe.cuda_block_drafter import CudaDflash2Drafter
from shifter.recipes.proposals import NEVER, ProposalStrategy, WindowPolicy
from shifter.recipes.shifter.qwen4_moe.dflash2_policy import tuning_from
from shifter.recipes.shifter.qwen4_moe.hip import DRAFT_MS, NARROW_PASS, VERIFY_MS

ROUND_MS = tuple(ms + DRAFT_MS for ms in VERIFY_MS.values())        # what ExternalVerification.drafted_costs gives


def drafter(settings, tree=True, rows=0):
    """The drafter of the R9700 with its default profile and `settings`, one sequence whose next block the card queues."""
    tuning = tuning_from({**NARROW_PASS, **settings}, tree, rows)
    made, prices, trees = object.__new__(CudaDflash2Drafter), [], []
    state = Fake(cut=0, usual=None, index=0)
    made.sequence = Fake(history=[1] * 10, first=0, ctx_end=10, state=state, policy=WindowPolicy(tuning, costs=ROUND_MS), ahead=None)
    made.tuning, made.sequences, made.features, made.strategy, made.depth = tuning, [made.sequence], None, ProposalStrategy(tuning, Fake(takes_trees=True, tree_side_depth=lambda *_: -1)), 7
    made.drafter = Fake(native=Fake(set_cut=lambda slot, worth, trust: prices.append(worth), set_tree=lambda slot, *tree: trees.append(tree), follows=True), record={},
                        grown=lambda state, temperature: [7, *[5] * 8, *range(8), *struct.unpack('7I', struct.pack('7f', *(-0.1 * n for n in range(1, 8))))])
    made.planned, made.next_rows = None, 0
    made.trees = trees
    made.before_window(0, 5)
    return made, prices


def drafted(made, chances):
    """The guesses that the next window takes of a block with these confidences."""
    made._most, made._rows = 7, 1
    draft, = made.strategy.propose([made.sequence], [made._offered(made.sequence, [5] * 7, chances)], [3], 7)
    return len(draft)


@pytest.mark.parametrize("tree", [False, True])
def test_the_default_cuts_on_the_card_and_says_so(tree):
    made, prices = drafter({}, tree)
    assert prices == [made.sequence.policy.row_worth(7)] and len(prices[0]) == 8
    assert made.trees == ([(7, 1.5, made.sequence.policy.row_worth(7))] if tree else [])     # the common tree, at this card's own costs
    assert made.described()["one sequence"] == "by the drafter's confidence"


@pytest.mark.parametrize("rows", [2, 4, 8])
@pytest.mark.parametrize("tree", [False, True])
def test_a_width_that_the_profile_names_is_kept(rows, tree):
    made, prices = drafter({}, tree, rows)
    assert made.plan_next() == rows                         # the pass that is queued for it
    assert prices == [[NEVER] * (rows - 1) + [0.0]] and made.trees == ([(7, 1.5, prices[0])] if tree else [])     # one rule on the card, for every width
    assert 1 + drafted(made, [0.05] * 7) == rows
    assert made.described()["one sequence"] == f"{rows} rows, as the profile asks"


def test_a_window_is_no_wider_than_the_pass_that_was_queued_for_it():
    made, _ = drafter({})
    state = made.sequence.state
    assert made.plan_next() == 8                            # nothing is known of the text yet
    state.usual, state.wanted, state.cut = 3.2, 3.2, 7
    assert made.plan_next() == 4 and drafted(made, [0.9] * 7) == 3


def test_what_failed_in_a_begun_round_is_raised_when_the_request_gives_it_up():
    def fail():
        raise RuntimeError("the pass failed")
    made, _ = drafter({})
    made.program, made.begun = Fake(abandon_drafted=fail), {0: (10, 5, 7)}
    with pytest.raises(RuntimeError, match="the pass failed"):
        made.abandon(0)
    made.abandon(0)                                         # nothing is open any more
