"""DFlash2 on one CUDA card: the native CUDA program verifies and the multi-slot block drafter drafts beside it.

The batched speculative execution (`types.cuda.speculation.MtpExecution`) drives `backend.program`. This adapter is that
program: drafts come from a `shifter.recipes.drafting.Drafter` (`CudaDflash2Drafter`), verification and commit are the native
batched verifier's (MTP depth 7, external drafts adopted by `adopt_proposals`, no MTP weights). The drafter sees every processed and committed token.
"""
from __future__ import annotations

from shifter.recipes.native_tree import packed_trees
from shifter.recipes.proposals import trees_of

DRAFT_ROWS = 8          # the widest window of drafts: the pending token and seven proposals


class Dflash2Program:
    """The native program as the speculative execution sees it, with DFlash2 proposals."""

    # The native combined draft+verify entry points use the MTP head: hide them so the execution drafts here.
    propose_verify_batch = None
    draft_verify = None

    def __init__(self, program, drafter, features, padded_rows=0):
        self._program = program
        self.features = features         # the collector of feature rows, or None when the drafter reads the program's own
        self.drafter = drafter
        self.padded_rows = padded_rows  # the context size where one row verifies as a window of two, else 0
        self._windows = {}
        self._single = set()            # slots whose open window has one row, verified and committed alone
        self._next = {}                 # slot: the pending token after the coming commit (expect_next)
        if not (getattr(drafter, "follows", False) and hasattr(program, "verify_greedy")):
            self.propose_verify_greedy_batch = None         # the execution reads scores

    def __getattr__(self, name):
        return getattr(self._program, name)

    # ---- drafts ----

    def draft_batch(self, slots, pending, count):
        return self.drafter.draft_batch(list(slots), [int(t) for t in pending], int(count))

    def draft(self, slot, pending, count):
        return self.draft_batch([slot], [pending], count)[0]

    # ---- verification ----

    def verify_batch(self, slots, ids, *scores, trees=None):
        """``trees``: the parents of every window's rows (proposals.Window), () for a line."""
        if len(slots) == 1 and len(ids[0]) == 1:        # no drafts: the native batch takes windows of two rows or more
            return self.verify(slots[0], ids[0], *scores)
        for slot, window in zip(slots, ids, strict=True):
            self._windows[slot] = [int(t) for t in window]
        self._adopt(slots, ids)
        return self._program.verify_batch(list(slots), ids, *scores, **packed_trees(trees))

    def begin_greedy_round(self, slot, pending, count):
        """Start `propose_verify_greedy_batch` of these arguments, if the program can run it beside the caller. That call then ends it."""
        begin = getattr(self.drafter, "begin_round", None)
        if begin is None or not 0 < count < DRAFT_ROWS or self.propose_verify_greedy_batch is None:
            return False
        if not begin(self._program, slot, int(pending), int(count)):
            return False
        self._windows[slot] = [int(pending)]
        return True

    def propose_verify_greedy_batch(self, slots, pending, count, drafts=None):
        """A greedy round: the best token of every row, read ahead of the drafter's next block, which the card runs meanwhile."""
        if drafts is None and len(slots) == 1 and 0 < count < DRAFT_ROWS:
            self._windows[slots[0]] = [int(pending[0])]         # open from here on, for an abort
            round_ = self.drafter.drafted_round(self._program, slots[0], int(pending[0]), int(count))
            if round_ is not None:
                draft, best = round_
                self._windows[slots[0]] = [int(pending[0]), *draft]
                return [draft], [tuple(best)]
            del self._windows[slots[0]]
        if drafts is None:
            draft = getattr(self.drafter, "draft_window", None) or self.draft_batch
            drafts = draft(list(slots), [int(token) for token in pending], int(count))
        ids = [[int(token), *map(int, draft)] for token, draft in zip(pending, drafts, strict=True)]
        width = len(ids[0])
        trees = packed_trees(trees_of(drafts).get("trees"))
        # Where the program's rounds were measured, several sequences share a pass with a row each: it has more than one row.
        alone = len(slots) == 1 or self.drafter.strategy.shared is None
        if width == 1 and alone and self.padded_rows and all(len(self.drafter.sequences[slot].history) + 2 <= self.padded_rows for slot in slots):
            # A window of one row has kernels of its own. One of two rows has a step's arithmetic, and its second row is never accepted.
            ids = [window * 2 for window in ids]
            self._windows.update(zip(slots, ids, strict=True))
            self._adopt(slots, ids)
            return drafts, [(best,) for best in self._program.verify_greedy(list(slots), [t for window in ids for t in window], 2)[::2]]
        if width == 1 and alone:        # no window to accept on the card: the row's scores
            winners = []
            for slot, window in zip(slots, ids, strict=True):
                scores, _ = self.verify(slot, window)
                winners.append((int(scores.reshape(-1).argmax()),))
            return drafts, winners
        for slot, window in zip(slots, ids, strict=True):
            self._windows[slot] = window
        self._adopt(slots, ids)
        behind = self.drafter.before_window(slots[0], int(pending[0])) if len(slots) == 1 and width <= DRAFT_ROWS else None
        rows = {} if behind is None or not (planned := self.drafter.plan_next()) else {"next_rows": planned}
        if trees and len(slots) == 1:
            best = self._program.verify_greedy(list(slots), ids[0], width, *(behind or ()), **rows, **trees)
            window, best = self.drafter.chain_of(drafts[0].tree, ids[0], best)
            self._windows[slots[0]] = window
            if behind is not None:
                self.drafter.queued(slots[0], window, best)
            return [window[1:]], [best]
        best = self._program.verify_greedy(list(slots), [t for window in ids for t in window], width, *(behind or ()), **rows, **trees)
        winners = [tuple(best[i * width:(i + 1) * width]) for i in range(len(slots))]
        if behind is not None:
            self.drafter.queued(slots[0], ids[0], winners[0])
        return drafts, winners

    def _adopt(self, slots, ids):
        if len(ids[0]) > DRAFT_ROWS:    # supplied tokens: the program opens that window itself
            return
        self._program.adopt_proposals(list(slots), [int(t) for window in ids for t in window], len(ids[0]))

    def verify(self, slot, ids, *scores, tree=()):
        if len(ids) > 1:                # one arithmetic for a sequence alone and for several, and the faster one from three rows
            return self.verify_batch([slot], [ids], *scores, trees=[tree] if tree else None)
        self._windows[slot] = [int(t) for t in ids]
        self._adopt([slot], [ids])
        self._single.add(slot)
        return self._program.verify(slot, ids, *scores)

    # ---- commit ----

    def _committed(self, slot, count, path=None):
        window = self._windows.pop(slot, None)
        if window is not None and count:
            if path:
                window = [window[row] for row in path]
            if self.features is not None:
                self.features.commit(slot, self.features.committed(slot), count)
            self.drafter.commit(slot, window[:count])

    def expect_next(self, slot, token):
        """The pending token of the slot's next round, known before its `commit`: the commit queues that round's draft
        first, so the drafter runs while the target's rows are committed."""
        self._next[slot] = int(token)

    def commit_batch(self, slots, counts, paths=None):
        """``paths``: of each window that is a draft tree, the rows that stay (`SpeculativeProposal.path`); None: its first ``counts``."""
        if len(slots) == 1 and slots[0] in self._single:
            return self.commit(slots[0], counts[0])
        paths = [tuple(path)[:count] if path else () for path, count in zip(paths or [None] * len(slots), counts, strict=True)]
        moved = {"paths": [list(path) or None for path in paths]} if any(paths) else {}
        if len(slots) == 1 and slots[0] in self._next and not moved:
            return self._commit_following(slots[0], counts[0], lambda: self._program.commit_batch(list(slots), list(counts)))
        self._program.commit_batch(list(slots), list(counts), **moved)
        for slot, count, path in zip(slots, counts, paths, strict=True):
            following = self._next.pop(slot, None)
            self._committed(slot, count, path)
            if moved and len(slots) == 1 and following is not None and count and (launch := getattr(self.drafter, "launch_ahead", None)) is not None:
                launch(slot, following)         # behind the commit, which moved the rows of the path that this draft reads

    def commit(self, slot, count, path=None):
        if path:
            return self.commit_batch([slot], [count], [path])
        self._single.discard(slot)
        if slot in self._next:
            return self._commit_following(slot, count, lambda: self._program.commit(slot, count))
        self._program.commit(slot, count)
        self._committed(slot, count)

    def _commit_following(self, slot, count, native):
        """A commit whose next pending token is known: the drafter commits and queues that round's draft, then the target
        commits. The draft reads committed history and feature rows that verification wrote, nothing the commit changes."""
        following = self._next.pop(slot)
        self._committed(slot, count)
        launch = getattr(self.drafter, "launch_ahead", None)
        if count and launch is not None:
            launch(slot, following)
        native()

    def abort(self, slot):
        self._windows.pop(slot, None)
        self._next.pop(slot, None)
        self._single.discard(slot)
        self._program.abort(slot)
        if (abandon := getattr(self.drafter, "abandon", None)) is not None:
            abandon(slot)

    # ---- sequence events ----

    def processed(self, slot, tokens, start):
        if self.features is not None:
            self.features.commit(slot, int(start), len(tokens))
        self.drafter.extend(slot, [int(t) for t in tokens], int(start))

    def reset_slot(self, slot):
        self._windows.pop(slot, None)
        self._next.pop(slot, None)
        self._single.discard(slot)
        if self.features is not None:
            self.features.reset(slot)
        self.drafter.reset(slot)

    def save(self, slot):
        return self.drafter.save(slot)

    def resume(self, slot, state):
        if self.features is not None:
            self.features.resume(slot, len(state.text))
        self.drafter.resume(slot, state)

    def close(self):
        self.drafter.close()
        if self.features is not None:
            self.features.close()


def attach(execution, settings, round_ms):
    """Give a CUDA execution that runs alone DFlash2 drafts: returns the adapter that replaces `execution.mtp`'s program. ``round_ms``: what rounds of 1 to 8 rows
    cost there with their draft (ExternalVerification.drafted_costs), or None where nothing was measured, as with experts in RAM."""
    from .cuda_block_drafter import CudaDflash2Drafter
    from .companions import DRAFTER_LAYERS
    from .dflash2_policy import tuning_from

    overrides = settings.get("overrides") or {}
    require_drafter(execution.program, overrides)
    # The program computes and records every feature: the drafter reads its rings, and nothing collects rows.
    execution.program.record_features(list(DRAFTER_LAYERS), on_card=True)
    tuning = tuning_from(overrides, settings["tree"], settings["rows"])
    options = {name.removeprefix("dflash2_"): overrides[name] for name in ("dflash2_causal", "dflash2_direct", "dflash2_chained", "dflash2_container") if name in overrides}
    drafter = CudaDflash2Drafter(execution.program, execution.capacity, None, execution.directory, settings["depth"],
                                 settings["draft_model"], tuning, overrides.get("dflash2_head_rows"),
                                 runtime_q8=bool(overrides.get("dflash2_runtime_q8", 0)),
                                 options=options,
                                 round_ms=round_ms)
    exact = overrides.get("narrow_pass", 0) > 1 and overrides.get("row_exact", 1)
    return Dflash2Program(execution.program, drafter, None, execution.context_size if exact else 0)


def require_drafter(program, overrides, chained=False):
    """Refuse a program that the CUDA block drafter cannot run beside. An NVIDIA card drafts on CUDA or not at all. `chained`: HIP's kernels,
    which can also score the whole head (a control for measurements)."""
    if overrides.get("dflash2_head_rows") == 0 and not (chained or overrides.get("dflash2_chained")):
        raise ValueError("DFlash2 on an NVIDIA GPU cannot score the whole output head: dev_overrides.dflash2_head_rows is 0")
    if not getattr(program, "supports_block_drafter", False):
        raise ValueError("DFlash2 on an NVIDIA GPU needs the target's whole packed output head in that GPU's memory; "
                         "use speculative.method: mtp, or draft on the GPU of the last layers")
