"""Speculation over a chain of stages: windows run on every stage, and all of them keep the same accepted prefix."""
import numpy as np

from shifter.recipes.proposals import trees_of
from shifter.recipes.stages import PackedStagedExecution
from shifter.recipes.speculation import BatchedSpeculation
from shifter.runtime.cleanup import Resources, attempt, or_return, raise_first

ROUNDS = 2      # score rows of a sequence that may exist at once: its next round can start while its last one is still held

DRAFTER = ("draft_batch", "extend", "commit", "reset", "close")
STAGE = ("verify", "commit")
FEATURE_STAGE = ("capture_features", "read_features")


def host_score_bytes(sequences, window, vocabulary, supplied=0):
    """RAM for the FP32 score rows of verification: every sequence's window, for each of the rounds that may overlap, or one
    sequence's window of ``supplied`` rows."""
    return ROUNDS * max(sequences * window, supplied) * vocabulary * 4


class QueuedRound:
    """Work of an overlapped round on its way through the stages: its windows, or its commits."""

    def __init__(self, execution, futures, scores=None):
        self.execution, self.futures = execution, futures
        self.scores = scores            # host rows its windows write, valid once it is done

    def done(self):
        return all(future.done() for future in self.futures)

    def result(self):
        with self.execution._run_stages():
            for future in self.futures:
                future.result()


class StagedVerification:
    """What the shared speculation driver asks of a target program, for a layer split.

    ``drafter`` proposes the windows (`shifter.recipes.drafting.Drafter`); it may run on any GPU. ``features`` collects
    the hidden rows it reads (`shifter.recipes.features.FeatureCollector`), or is None. Two rounds of different sequences
    may overlap if the bridge allows it: one is sampled, committed and drafted again while the other is verified.

    A window is open from `verify_batch` to `commit_batch`. Until then nothing about it is visible: every stage, then the
    features, then the drafter's history and the position move to the accepted prefix. An error in between fails the
    whole execution, because the stages may disagree; no later step can run on them.
    """

    single_row = drafts_concurrently = False
    host_scores = True                  # rounds may overlap without device score buffers

    def __init__(self, execution, drafter, features=None, overlap=True):
        self.overlapped = overlap and getattr(execution.bridge, "overlaps_rounds", False)
        self.execution, self.bridge, self.drafter, self.features = execution, execution.bridge, drafter, features
        self.windows = {}               # verified and not committed: slot -> (first position, tokens)
        if hasattr(drafter, "verifier"):        # it may propose trees, where every stage takes them
            drafter.verifier = self.bridge
        if getattr(self.bridge, "verifies_greedy", False):      # the shared driver asks for this call by name
            self.propose_verify_greedy_batch = self._propose_verify_greedy

    # ---- a sequence outside speculation ----

    def reset(self, slot):
        self.windows.pop(slot, None)
        if self.features is not None:
            self.features.reset(slot)
        self.drafter.reset(slot)

    def processed(self, slot, tokens, start):
        """Prompt chunks and ordinary steps: every stage has run these tokens."""
        if self.features is not None:
            self.features.commit(slot, start, len(tokens))
        self.drafter.extend(slot, tokens, start)

    # ---- rounds ----

    def draft_batch(self, slots, pending, count, overlapped=False):
        """``overlapped``: another round of other sequences runs meanwhile (`shifter.recipes.drafting.Drafter`)."""
        with self.execution._run_stages():
            finish = getattr(self.bridge, "finish_prefill", None)
            if finish is not None:          # the drafter reads the prompt's features and may share a stage's device
                finish()
            return self.drafter.draft_batch(slots, pending, count, **({"overlapped": True} if overlapped else {}))

    def draft(self, slot, pending, count):
        return self.draft_batch([slot], [pending], count)[0]

    def verify_batch(self, slots, ids, scores=None, trees=None):
        """``trees``: the parents of every window's rows (`proposals.Window`), () for a line. Without ``scores``, the address of a device buffer, the last stage writes FP32 rows to host memory. They are
        returned with a None, as the programs of one GPU do."""
        host, scores, row_bytes = self._score_rows(len(slots) * len(ids[0]) if ids else 0, scores)
        self._verify(slots, ids, scores, row_bytes, trees=trees)
        return host, None

    def _propose_verify_greedy(self, slots, pending, count, drafts=None):
        """A round of greedy sequences: the drafts and the best token of every row. No score leaves the last stage."""
        drafts = self.draft_batch(slots, pending, count) if drafts is None else drafts
        windows = [[token, *tokens] for token, tokens in zip(pending, drafts, strict=True)]
        winners = np.empty((len(slots), len(windows[0])), np.int32)
        self._verify(slots, windows, winners.ctypes.data, winners.itemsize, greedy=True, **trees_of(drafts))
        return drafts, winners

    def _verify(self, slots, ids, scores, row_bytes, greedy=False, trees=None):
        if self.windows:
            raise RuntimeError("previous staged verification is still active")
        if not slots or len(slots) != len(ids) or len(set(slots)) != len(slots) or any(len(w) != len(ids[0]) for w in ids):
            raise ValueError("invalid staged verification windows")
        positions = [self.execution._positions[slot] for slot in slots]
        with self.execution._run_stages():
            self._open_features(slots, positions)
            self.bridge.verify_slots(list(slots), [list(window) for window in ids], positions=positions, scores=scores,
                                     row_bytes=row_bytes, **({"greedy": True} if greedy else {}), **({"trees": list(trees)} if trees else {}))
            self.windows = {slot: (start, window) for slot, start, window in zip(slots, positions, ids)}

    def _open_features(self, slots, positions):
        if self.features is not None:
            for slot, position in zip(slots, positions):
                self.features.open_window(slot, position)

    def _score_rows(self, count, address):
        """Where the last stage writes its scores: BF16 at a device address, or FP32 rows on the host."""
        vocabulary = self.execution.vocabulary
        if address is not None:
            return None, address, vocabulary * 2
        host = np.empty((count, vocabulary), np.float32)
        return host, host.ctypes.data, vocabulary * 4

    def verify(self, slot, ids, scores=None, tree=()):
        return self.verify_batch([slot], [ids], scores, [tree] if tree else None)

    def commit_batch(self, slots, counts, paths=None):
        """Every stage commits before the drafter or the scheduler sees a new position. ``paths``: of each window that is a draft tree, the rows
        that stay (`SpeculativeProposal.path`); None: its first ``counts``."""
        self._commit(slots, counts, self.bridge.commit_slots, paths)

    def _commit(self, slots, counts, commit, paths=None):
        # The first rows of a window are where they belong, whether it was a tree or not.
        paths = [None if path is None or tuple(path[:count]) == tuple(range(count)) else tuple(path[:count])
                 for path, count in zip(paths or [None] * len(slots), counts)]
        if (len(set(slots)) != len(slots) or len(slots) != len(counts) or
                any(slot not in self.windows or not 0 <= count <= len(self.windows[slot][1])
                    for slot, count in zip(slots, counts))):
            raise ValueError("invalid staged commit")
        with self.execution._run_stages():
            queued = commit(list(slots), list(counts), **({"paths": paths} if any(paths) else {}))
            for slot, count, path in zip(slots, counts, paths, strict=True):
                start, window = self.windows.pop(slot)
                if path:
                    window = [window[row] for row in path]
                if self.features is not None and self.features.commit(slot, start, count, **({"path": path} if path else {})):
                    for future in queued or ():         # the next draft reads rows that this commit moves
                        future.result()
                self.drafter.commit(slot, window[:count])
                self.execution._positions[slot] = start + count
        return queued

    def commit(self, slot, count, path=None):
        self.commit_batch([slot], [count], [path])

    # ---- overlapped rounds ----

    def verify_async(self, slots, ids, scores, trees=None):
        """Queue one round. Its windows stay open until `commit_overlapped`. ``scores`` is as in `verify_batch`."""
        slots = list(slots)
        if (not self.overlapped or not slots or len(slots) != len(ids) or len(set(slots)) != len(slots) or
                len(ids[0]) < 2 or any(len(window) != len(ids[0]) for window in ids) or
                any(slot in self.windows for slot in slots)):
            raise ValueError("invalid overlapped verification windows")
        positions = [self.execution._positions[slot] for slot in slots]
        host, scores, row_bytes = self._score_rows(len(slots) * len(ids[0]), scores)
        with self.execution._run_stages():
            self._open_features(slots, positions)
            futures = self.bridge.verify_async(slots, [list(window) for window in ids], positions=positions,
                                               scores=scores, row_bytes=row_bytes, **({"trees": list(trees)} if trees else {}))
            self.windows.update({slot: (start, window) for slot, start, window in zip(slots, positions, ids)})
        return QueuedRound(self.execution, futures, host)

    def commit_overlapped(self, slots, counts, paths=None):
        """The last stage has committed on return, so the next round can be drafted. The other stages commit when the
        returned round is done. The positions here are then those of the next round, not yet of a committed one:
        nobody may be told of them before. A commit that fails ends the whole execution."""
        return QueuedRound(self.execution, self._commit(slots, counts, self.bridge.commit_async, paths))

    def abandon_overlapped(self):
        self.bridge.abandon_rounds()

    def flush_overlapped(self):
        self.bridge.finish_rounds()

    def abort(self, slot):
        if self.execution._failed:      # the stages may disagree about this window: nothing can be committed any more
            self.windows.pop(slot, None)
        elif slot in self.windows:
            self.commit(slot, 0)

    def close(self):
        errors = []
        attempt(errors, self.drafter.close)
        if self.features is not None:
            attempt(errors, self.features.close)
        raise_first(errors)


class SpeculativeStagedExecution(PackedStagedExecution):
    """A layer split that drafts and verifies, for any model and any drafter.

    A recipe calls :meth:`speculate` once, from its constructor or right after it. It supplies a drafter
    (`shifter.recipes.drafting.Drafter`), a feature collector if the drafter reads the target's hidden rows, and stage
    kernels with ``verify`` and ``commit``. Everything else is here: slots, positions, the round's transaction, what
    happens when a sequence starts, and the order of teardown.

    Scores reach the sampler as FP32 rows on the host. A recipe whose last stage scores into device memory sets
    ``device_scores`` and overrides ``_score_buffer``.
    """

    device_scores = False
    _score_grant = None
    closed = False
    program = speculation = None

    @property
    def _live(self):
        return self._slots

    def speculate(self, drafter, depth, *, method, external=None, features=None, overlap=True, transaction=BatchedSpeculation,
                  **options):
        """``method`` names the drafter in every report. ``external`` says which windows of supplied tokens the stages verify
        (`shifter.recipes.drafting.common_verification`); it does not depend on ``depth``, the drafter's longest proposal.
        ``transaction`` may be a subclass of `BatchedSpeculation` that chooses the length of the windows."""
        def lacks(what, owner, names):
            missing = [name for name in names if not callable(getattr(owner, name, None))]
            if missing:
                raise TypeError(f"{what} {type(owner).__name__} cannot speculate: it has no {', '.join(missing)}")
        with Resources() as parts:                  # the stages belong to the caller until this is done
            if features is not None:
                parts.callback(features.close)
            if callable(getattr(drafter, "close", None)):
                parts.callback(drafter.close)
            lacks("the drafter", drafter, DRAFTER)
            for stage in self.bridge.stages:
                lacks("the stage kernel", stage.kernel, STAGE + (FEATURE_STAGE if features is not None else ()))
            self.program = StagedVerification(self, drafter, features, overlap)
            self.speculation = transaction(self, depth, **options)
            self.speculation.method = method
            self.speculation.external = external
            if external is not None and external.greedy_rows:
                for stage in self.bridge.stages:
                    stage.kernel.verify_window = external.greedy_rows[-1]
            parts.keep()
        return self

    def reserve_host_scores(self, account, window, supplied=0):
        """Charge the score rows of host verification, windows of ``window`` rows or one of ``supplied`` rows, to ``account``. Held until `close`, so a round cannot run out of its grant half way. Without an
        account nothing is charged."""
        if account is not None and not self.device_scores and self._score_grant is None:
            self._score_grant = account.allocate(host_score_bytes(self.capacity, window, self.vocabulary, supplied))

    def release_host_scores(self):
        grant, self._score_grant = self._score_grant, None
        if grant is not None:
            grant.free()

    def reserve(self, count):
        slots = super().reserve(count)
        if self.program is not None:
            with or_return(self.release, slots):
                for slot in slots:
                    self.program.reset(slot)
        return slots

    def _processed(self, slot, tokens, start):
        if self.program is not None:
            self.program.processed(slot, tokens, start)

    def capabilities(self, mode):
        return {**super().capabilities(mode), "mtp_depth": self.speculation.depth if self.speculation else 0}

    def speculative_statistics(self):
        if self.speculation is None:
            return None
        statistics = dict(self.speculation.statistics)
        drafter = getattr(self.program.drafter, "statistics", None)
        if drafter:
            statistics["drafter"] = {**getattr(self.program.drafter, "record", {}), **drafter}
        if self.program.features is not None:
            statistics["features"] = dict(self.program.features.statistics)
        return statistics

    def close(self):
        """The drafter goes before the stages whose state and features it reads. What fails is retried by another call."""
        self.closed = True
        errors = []
        if self.program is not None:
            attempt(errors, self.program.close)
        if attempt(errors, super().close):          # its workers write into the score rows
            self.release_host_scores()
        raise_first(errors)
