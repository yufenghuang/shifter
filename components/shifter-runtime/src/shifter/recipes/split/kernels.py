"""Stages behind the shared, host-mediated transport (recipes/chain.py and recipes/head.py).

Nothing here depends on which vendors are neighbours. A stage supplies two things: a kernel that runs its layers
between host rows, and the scores of any range of LM head rows for a head input in host memory.
"""
import ctypes

import numpy as np

from shifter.recipes.chain import CardClocks, ChainBridge, ChainStage, RowFormat, StageSpec
from shifter.recipes.head import DistributedHead
from shifter.recipes import native_tree
from shifter.recipes.native_tree import packed_trees
from shifter.recipes.types.native_runtime import NATIVE, clock_keeper, device_uuids
from shifter.runtime.transfer import EngineEndpoint, Handoff

from .rings import NativeFeatures, SyclFeatures
from .speculation import pass_rows


def narrow(row, convert, out=None):
    """FP32 rows as BF16 bits, by the host code ``convert`` of the engine that reads them."""
    row = np.ascontiguousarray(row, dtype=np.float32)
    out = np.empty(row.size, np.uint16) if out is None else out
    convert(row, out)
    return out


class RowKernel:
    """The parts every backend shares. Rows cross as FP32 or BF16; the size of a payload says which."""

    packed_rows = 8                             # sequences of one ordinary step; generic_bridge widens it

    def __init__(self, stage, elements):
        self.stage, self.program, self.elements = stage, stage.program, elements
        self.head = None                        # DistributedHead when other stages score some rows
        self.sent = 0                           # bytes of the last output
        self.ahead = None                       # the running preparation of this stage's next work

    def reset(self, slot):
        self.stage.reset(slot)

    def attach_media(self, slot, media):
        self.stage.attach_media(slot, media)

    def _arbitrate(self, count, start):
        """Before a step of ``count`` tokens: the stage's caches may change size now, and at no other time."""
        arbitrate = getattr(self.stage, "_arbitrate", None)
        if arbitrate is not None:
            arbitrate(count, start)

    features = None                             # the engine's ring of the hidden rows a drafter reads

    def _features(self):
        raise NotImplementedError

    def capture_features(self, spec, layers, max_window):
        self.features = self._features()
        return self.features.capture_features(spec, layers, max_window)

    def read_features(self, slot, layer, first, last, out):
        self.features.read_features(slot, layer, first, last, out)

    def close(self):
        self.stage = self.program = self.head = self.features = None

    def payload_bytes(self, count):
        return self.sent

    def incoming(self, buffer, count):
        if buffer is None:
            return None
        size, values = buffer.handle.data.size, count * self.elements
        if size not in (values * 2, values * 4):
            raise ValueError(f"{size} bytes are not {count} rows of FP32 or BF16")
        return buffer.handle.rows(np.uint16 if size == values * 2 else np.float32, values)

    def leave(self, buffer, rows):
        buffer.handle.put(rows)
        self.sent = buffer.handle.data.size


class SyclKernel(RowKernel):
    """An Intel SYCL stage. It reads both formats and writes FP32 rows, or BF16 rows for wide prompt
    chunks when the engine keeps them in plain order."""

    copies_windows = True                       # its feature rows are in VRAM, and a read waits for the device

    def __init__(self, stage, elements):
        super().__init__(stage, elements)
        self.mixed = None                       # the head input on this device while the head runs
        self.input = None
        self.head_range = None                  # the LM head rows this stage scores for a later one
        self.own_range = None                   # those a final stage scores behind its own step
        self._scoring = False                   # they are being scored now
        self.windows = {}                       # verified and not committed: slot -> (state before it, tokens)
        self.verify_rows = 8 if hasattr(self.program, "verify_windows_scored") else 0       # of a pass; generic_bridge widens it
        self.open_rounds = 8                    # a snapshot per sequence: rounds of different ones do not meet
        self.program.bf16_stage_rows = getattr(self.program, "LINEAR_BF16_ROWS", False)

    def close(self):
        if self.program is not None:
            self._ready(discard=True)
        super().close()
        self.mixed = self.input = None

    def reset(self, slot):
        self._ready(discard=True)
        self.windows.pop(slot, None)
        super().reset(slot)

    def _features(self):
        return SyclFeatures(self.program, self.program.slots)

    def read_features(self, *args):
        self._ready()                           # the device records one thing at a time
        super().read_features(*args)

    def prepare(self, run):
        """Record this stage's next work while the other GPUs compute. ``run`` starts it on the stage's thread."""
        if not hasattr(self.program, "record_ahead") or getattr(self.stage, "arbitration", None) is not None or getattr(
                self.stage, "drafter", None) is not None:
            return      # recorded commands would hold caches that may change size, and leave no rows for a drafter
        if self.own_range is not None:
            self.ahead = run(self.program.record_ahead, None, (*self.own_range, self.head is not None))
        else:
            self.ahead = run(self.program.record_ahead, self.head_range)

    def _ready(self, part=None, discard=False):
        """Wait for the preparation. True if its next part is ``part``; anything else recorded is dropped."""
        ahead, self.ahead = self.ahead, None
        if ahead is not None:
            try:
                ahead.result()
            except Exception:
                if not discard:                 # a reset does not care what became of dropped work
                    raise
        found = (getattr(self.program, "_ahead", None) or [None])[0]
        if found is not None and (discard or found != part):
            self.program.cancel_ahead()
            return False
        return found is not None

    def run(self, slot, ids, start, incoming, outgoing, outputs):
        p = self.program
        if self._ready("step" if len(ids) == 1 and outgoing is not None and p.positions[0] == start else None):
            return self.leave(outgoing, p.finish_step(ids[0], self._wide(incoming)))
        self._arbitrate(len(ids), start)
        result = self.stage.run(ids, start, tuple(outputs), self.incoming(incoming, len(ids)), False, slot)
        if outgoing is None:
            return result
        self.leave(outgoing, result)

    def run_packed(self, slots, ids, positions, incoming, outgoing, greedy):
        """A final stage scores the whole head for these rows, whatever the split of the ordinary step."""
        self._ready()
        self._arbitrate(len(ids), max(positions))
        result = self.stage.run_packed(slots, ids, positions, self.incoming(incoming, len(ids)), greedy)
        if outgoing is None:
            return [int(token) for token in result] if greedy else list(result)
        self.leave(outgoing, result)

    tree_rows = native_tree.ROWS

    @property
    def takes_trees(self):
        return bool(getattr(self.program, "takes_trees", False)) and self.stage.drafter is None

    def tree_refusal(self):
        return "the stage has a drafter of its own" if self.stage.drafter is not None else self.program.tree_refusal()

    def tree_side_depth(self, *window):
        return self.program.tree_side_depth(*window)

    def verify(self, slots, windows, positions, incoming, outgoing, scores, trees=None):
        """Windows with a snapshot of the recurrent state after every row, so that commit() can go back to any of them."""
        rows = self._verified(slots, windows, positions, incoming, trees=trees)
        if outgoing is None:
            rows = np.ascontiguousarray(rows, dtype=np.float32)
            ctypes.memmove(scores, rows.ctypes.data, rows.nbytes)
        else:
            self.leave(outgoing, rows)

    def verify_greedy(self, slots, windows, positions, incoming, outgoing, winners, trees=None):
        """`verify` of a final stage that picks the best token of every row on the card."""
        rows = np.ascontiguousarray(self._verified(slots, windows, positions, incoming, greedy=True, trees=trees), dtype=np.int32)
        ctypes.memmove(winners, rows.ctypes.data, rows.nbytes)

    def _verified(self, slots, windows, positions, incoming, greedy=False, trees=None):
        self._ready()
        self._arbitrate(len(windows[0]), max(positions))
        marks = [self.program.mark(slot) for slot in slots]
        rows = self.stage.verify(slots, windows, positions, self.incoming(incoming, len(slots) * len(windows[0])), greedy, trees or ())
        self.windows.update(zip(slots, zip(marks, windows)))
        return rows

    def commit(self, slots, counts, paths=None):
        p, paths = self.program, paths or [None] * len(slots)
        moved = [(self.windows[slot][0].start, path, slot) for slot, path in zip(slots, paths) if path]
        if moved:                               # the device records one thing at a time; their rows go to the positions of the text before anything reads those
            self._ready()
            p.keep_paths(moved)
        for slot, count, path in zip(slots, counts, paths, strict=True):
            mark, window = self.windows.pop(slot)
            if path:
                window = [window[row] for row in path] + [None] * (len(window) - count)
            if count < len(window):
                p.defer_restore(count, mark.start + count, slot, path or ())        # rides at the head of the next step
                p.rewind(mark, window, count, slot)

    def _wide(self, incoming):
        row = self.incoming(incoming, 1)
        if row is not None and row.dtype == np.uint16:
            row = (row.astype(np.uint32) << 16).view(np.float32)
        return row

    def _prepared_greedy(self, incoming):
        p = self.program
        hidden = p.start_tail(self._wide(incoming))
        if self.head is None:
            return self.own_range[0] + p.finish_tail()[1]
        self._scoring = True
        try:
            token = self.head.winner(hidden)
            if self._scoring:                   # this stage scores no rows itself
                p.finish_tail()
            return token
        except BaseException:
            p.abandon_ahead()
            raise
        finally:
            self._scoring = False

    def greedy(self, slot, token, position, incoming):
        p = self.program
        if self._ready("tail" if p.positions[0] == position else None):
            return self._prepared_greedy(incoming)
        self._arbitrate(1, position)
        p.parallel_head = self._split if self.head is not None else None
        try:
            return int(np.asarray(self.stage.run([token], position, (0,), self.incoming(incoming, 1), True)).item())
        finally:
            p.parallel_head = None

    def _split(self, mixed):
        row = self.program.weights.device.read_rows(mixed, [0], self.program.width)
        self.mixed = mixed
        try:
            return self.head.winner(row)
        finally:
            self.mixed = None

    def _project(self, hidden, first, stop, read):
        p = self.program
        device = p.weights.device

        def project(source):
            logits = p._logits_rows(1)
            p.weights.project_packed(self.stage.head_tensor, (), row_offset=first,
                                     rows=stop - first, resident_input=source, resident_output=logits)
            return read(device, logits)

        if self.mixed is not None:              # this stage computed the head input: its step is still being recorded
            return project(self.mixed)
        self._ready()
        if self.input is None:
            self.input = device.create_rows(p.width)
        batch = p.weights.begin_batch()
        try:
            device.write_rows(self.input, hidden)
            result = project(self.input)
        except BaseException:
            if batch:
                p.weights.end_batch(True)
            raise
        if batch:
            p.weights.end_batch()
        return result

    def head_scores(self, hidden, first, stop):
        return self._project(hidden, first, stop, lambda device, logits: np.asarray(
            device.read_rows(logits, [0], stop - first), np.float32).reshape(1, -1))

    def head_winner(self, hidden, first, stop):
        if self._scoring and (first, stop) == self.own_range:
            self._scoring = False
            score, index = self.program.finish_tail()
            return score, first + index
        if self.mixed is None and (first, stop) == self.head_range and self._ready("head"):
            score, index = self.program.finish_head(np.ascontiguousarray(hidden, dtype=np.float32).reshape(-1))
            return score, first + index

        def best(device, logits):
            if hasattr(device, "best_row"):         # score and index in one submission
                score, index = device.best_row(logits, stop - first)
                return score, first + index
            index = int(device.argmax_rows(logits, 1, stop - first)[0])
            return float(np.asarray(device.read_rows(logits, [index], 1)).item()), first + index
        return self._project(hidden, first, stop, best)


class NativeKernel(RowKernel):
    """A stage of the native engine (CUDA or HIP) with BF16 rows in pinned host memory."""

    verify_rows = 8                             # of a pass over the windows of several sequences; generic_bridge widens it
    own_range = (0, 0)                          # the LM head rows a final stage scores right behind its own step
    open_rounds = 1                             # the native verifier has one range for the rows of open windows
    _scored = False                             # the last step queued them, and nobody has taken the result

    def __init__(self, stage, elements):
        super().__init__(stage, elements)
        self.single = set()                     # slots whose open window of one row ran alone, on the path of one sequence

    def _features(self):
        return NativeFeatures(self.program, self.program.sequences)

    def _enter(self, buffer, count, view):
        row = self.incoming(buffer, count)
        if row is None:
            return
        if row.dtype == np.uint16:
            view[:] = row
        else:
            narrow(row, self.stage.native.rows_to_bf16, view)

    @property
    def chained(self):
        """Steps take the engine's batch path, as on one card (HIP's narrow pass). A split LM head needs the row of the
        other path, and so do scores for the host."""
        return self.stage.prepared.execution.chained_steps and self.head is None

    def run(self, slot, ids, start, incoming, outgoing, outputs):
        stage = self.stage
        if len(ids) == 1 and outgoing is None:
            return self._step(ids[0], start, incoming, outputs, slot)
        if len(ids) == 1 and self.chained:
            return self.run_packed([slot], ids, [start], incoming, outgoing, False)
        view = stage.view[:len(ids)].reshape(-1)
        self._arbitrate(len(ids), start)
        self._enter(incoming, len(ids), view)
        scores = self.program.execute_staged(ids, start, list(outputs) if stage.final else [],
                                             stage.placement.first_layer, stage.placement.stop_layer, 0, 0, slot)
        if outgoing is None:
            return scores
        self.leave(outgoing, view)

    def run_packed(self, slots, ids, positions, incoming, outgoing, greedy):
        """The rows of several sequences in one pass."""
        stage, p, count = self.stage, self.program, len(ids)
        self._arbitrate(count, max(positions))
        if outgoing is None:
            if stage.speculative:                     # only the single-row step also extends the draft layer's cache
                scores = [self._step(token, position, incoming, [0], slot, count, row)[0]
                          for row, (slot, token, position) in enumerate(zip(slots, ids, positions, strict=True))]
                return [int(np.argmax(row)) for row in scores] if greedy else scores
            self._load(incoming, count)
            if greedy:
                return p.execute_decode_batch_argmax(slots, ids)
            scores = stage.prepared.execution._score_buffer(count)
            p.execute_decode_batch(slots, ids, scores.data_ptr())
            return [scores[i] for i in range(count)]
        view = stage.view[:count].reshape(-1)
        self._enter(incoming, count, view)
        if count > 1 or self.chained:
            p.execute_stage_batch(slots, ids, stage.placement.first_layer, stage.placement.stop_layer)
            self.leave(outgoing, view)
            return
        p.execute_staged(ids, positions[0], [], stage.placement.first_layer, stage.placement.stop_layer, 0, 0, slots[0])
        self.leave(outgoing, view)

    tree_rows = native_tree.ROWS

    @property
    def takes_trees(self):
        return self.stage.external_drafts and bool(getattr(self.program, "takes_trees", False))

    def tree_refusal(self):
        return self.program.tree_refusal() if self.stage.external_drafts else "the stage has a drafter of its own"

    def tree_side_depth(self, *window):
        return self.program.tree_side_depth(*window)

    def verify(self, slots, windows, positions, incoming, outgoing, scores, trees=None):
        p, width, stage = self.program, len(windows[0]), self.stage
        trees = packed_trees(trees)
        single = self._alone(slots, width)
        tokens = [int(token) for window in windows for token in window]
        if stage.external_drafts:                         # otherwise the engine drafted these windows itself
            p.adopt_proposals(slots, tokens, width)
        if outgoing is not None:                          # an earlier stage hands on the rows of the whole window
            view = stage.view[:len(tokens)].reshape(-1)
            self._enter(incoming, len(tokens), view)
            p.verify_stage_batch(slots, tokens, width, stage.placement.first_layer, stage.placement.stop_layer, **trees)
            self.leave(outgoing, view)
            return
        if not single:
            self._load(incoming, len(slots) * width)
            p.verify_batch(slots, windows, scores, **trees)
        else:
            for row, (slot, window) in enumerate(zip(slots, windows, strict=True)):
                self._load(incoming, len(slots), row)
                p.verify(slot, window, scores + row * p.vocabulary * 2)

    def verify_greedy(self, slots, windows, positions, incoming, outgoing, winners, trees=None):
        """`verify` of a final stage that picks the best token of every row on the card."""
        p, width = self.program, len(windows[0])
        single = self._alone(slots, width)
        tokens = [int(token) for window in windows for token in window]
        if self.stage.external_drafts:
            p.adopt_proposals(slots, tokens, width)
        if not single:
            self._load(incoming, len(tokens))
            best = p.verify_greedy(slots, tokens, width, **packed_trees(trees))
        else:                                             # a greedy window of one sequence has two rows or more
            best = []
            for row, (slot, window) in enumerate(zip(slots, windows, strict=True)):
                self._load(incoming, len(slots), row)
                best.append(int(np.asarray(p.verify(slot, window)[0]).argmax()))
        rows = np.asarray(best, np.int32)                 # named: the address does not keep a temporary alive
        ctypes.memmove(winners, rows.ctypes.data, rows.nbytes)

    def _alone(self, slots, width):
        if single := width == 1 and len(slots) == 1:
            self.single.add(slots[0])
        return single

    def commit(self, slots, counts, paths=None):
        together = [(slot, count, path and list(path)) for slot, count, path in zip(slots, counts, paths or [None] * len(slots), strict=True)
                    if slot not in self.single]
        for slot, count in zip(slots, counts):
            if slot in self.single:
                self.single.discard(slot)
                self.program.commit(slot, count)
        if together:
            slots, counts, paths = map(list, zip(*together))
            self.program.commit_batch(slots, counts, **({"paths": paths} if any(paths) else {}))

    def reset(self, slot):
        self.single.discard(slot)
        super().reset(slot)

    def _load(self, incoming, count=1, only=None):
        """Upload the rows a final stage starts from, or only one of them."""
        if incoming is None:                        # the only stage starts from the tokens
            return
        rows = np.empty(count * self.elements, np.uint16)
        self._enter(incoming, count, rows)
        self.program._set_layer_split_input(rows if only is None else rows.reshape(count, -1)[only].copy())

    def _step(self, token, position, incoming, outputs, slot=0, count=1, only=None):
        self._arbitrate(1, position)
        if self.head is not None and outputs:
            self.program._set_head_export(False)
        self._load(incoming, count, only)
        return self.program.execute([token], position, list(outputs), slot)

    def greedy(self, slot, token, position, incoming):
        p = self.program
        self._arbitrate(1, position)
        if self.head is None:
            self._load(incoming)
            return p.execute_decode_batch_argmax([slot], [token])[0] if self.chained else p.execute_argmax([token], position, 0, 0)
        p._set_head_export(True, *self.own_range)
        self._scored = False
        self._load(incoming)
        p.execute_argmax([token], position, 0, 0)
        self._scored = self.own_range[1] > self.own_range[0]
        return self.head.winner((p._head_input().astype(np.uint32) << 16).view(np.float32))

    def head_scores(self, hidden, first, stop):
        return self.program._project_head(narrow(hidden, self.stage.native.rows_to_bf16), first, stop).reshape(1, -1)

    def head_winner(self, hidden, first, stop):
        if self._scored and (first, stop) == self.own_range:
            self._scored = False
            return self.program._take_head_best()
        return self.program._head_winner(narrow(hidden, self.stage.native.rows_to_bf16), first, stop)


def head_parts(config, stages):
    """(stage index, rows) in the order of the row ranges. A scalar ``head_rows`` keeps its meaning: the last
    SYCL stage takes the rows before the cut, and the CUDA stage (or the first stage) those after it."""
    counts, backends = config["head_counts"], [stage.backend for stage in config["stages"]]
    if counts:
        return [(i, rows) for i, rows in enumerate(counts) if rows]
    cut, rest = config["head_rows"], config["vocabulary"] - config["head_rows"]
    suffix = backends.index("cuda") if "cuda" in backends else 0
    prefix = max(i for i in range(len(stages)) if i != suffix)
    return [(prefix, cut), (suffix, rest)]


def generic_bridge(config, stages, elements, width, account, stack):
    """``stages`` are native stages in layer order, already attached. Host rows are charged to ``account``."""
    kernels = [(NativeKernel if stage.placement.backend in NATIVE else SyclKernel)(stage, elements) for stage in stages]
    rows = RowFormat("fp32 or bf16", elements * 4)          # the widest payload; every stage takes both
    chain, clocks = [], {}
    for stage, kernel in zip(stages, kernels):
        placement = stage.placement
        if kernel.verify_rows and config["resident_experts"]:
            kernel.verify_rows = kernel.packed_rows = pass_rows(config["model"].drafting, placement.backend, True)
        if len(stages) > 1 and placement.backend in NATIVE and placement.device_uuid not in clocks:
            keeper = clock_keeper(placement.backend, device_uuids(placement.backend).index(placement.device_uuid))
            clocks[placement.device_uuid] = None if keeper is None else CardClocks(keeper)
        endpoint = EngineEndpoint(f"{placement.backend}:{placement.device_uuid}:{placement.first_layer}", placement.backend)
        chain.append(ChainStage(StageSpec(placement.device_uuid, placement.first_layer, placement.stop_layer),
                                kernel, rows, rows, endpoint, clocks.get(placement.device_uuid)))
    parts = head_parts(config, stages)
    tail = len(stages) - 1
    head, ranges, first = None, [], 0
    for index, rows in parts:
        ranges.append((index, first, first + rows))
        first += rows
    if [index for index, _ in parts] != [tail]:
        head = DistributedHead([rows for _, rows in parts], [kernels[i].head_scores for i, _ in parts],
                               [kernels[i].head_winner for i, _ in parts],
                               local=next((n for n, (i, _) in enumerate(parts) if i == tail), None))
        stack.callback(head.close)
        kernels[tail].head = head
        for index, first, stop in ranges:
            if index != tail:
                kernels[index].head_range = (first, stop)
            else:
                kernels[tail].own_range = (first, stop)
        if kernels[tail].own_range is None:
            kernels[tail].own_range = (0, 0)
    else:
        kernels[tail].own_range = (0, config["vocabulary"])
    bridge = ChainBridge(chain, config["stages"][-1].stop_layer, max_rows=width, head_ranges=ranges, head=head,
                         handoff=lambda a, b, size: Handoff(a, b, size, account=account))
    stack.callback(bridge.close)
    return bridge
