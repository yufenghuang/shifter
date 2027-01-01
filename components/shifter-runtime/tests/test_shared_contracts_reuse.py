"""A second, synthetic recipe on every shared contract at once (B5): a small MoE that shares no code with Qwen4.

It runs on simulated devices, so it proves reuse of the infrastructure, not native execution or speed. The adapter below
is all a recipe has to supply. Placement, transfers, scheduling of stages, expert and KV residency, their arbitration,
accounting and the split LM head are the shared implementations.
"""
from collections import Counter

import numpy as np
import pytest

from shifter.recipes.chain import ChainBridge, ChainStage, RowFormat, StageSpec
from shifter.recipes.contracts import ExecutionBatch
from shifter.recipes.head import DistributedHead, partition_rows
from shifter.recipes.placement import CardOffer, LayerDemand, split_layers
from shifter.recipes.stages import PackedStagedExecution
from shifter.regions.shared.experts.manager import ExpertResidency, LayerExperts
from shifter.regions.shared.kv.manager import Geometry, SparseKV
from shifter.runtime.arbitration import Arbiter, ExpertBudget, SparseKVBudget
from shifter.runtime.memory import Claim, MemoryManager
from shifter.runtime.transfer import Handoff, HostBuffer
from test_transfer import FakeEndpoint

LAYERS, WIDTH, VOCAB, SEQUENCES, CONTEXT, BLOCK, ROWS = 6, 8, 96, 3, 96, 4, 16
EXPERTS = [8, 4, 8, 4, 8, 4]                    # expert counts, and so memory demand, differ between layers
ROW, EXPERT = WIDTH * 4, WIDTH * WIDTH * 4
OLDER, WINDOW, CHUNK, STAGING = 3, 2, 3, 2      # blocks read outside the window, window, cache chunk, staging slots
FORMAT = RowFormat("f32", ROW)


# --- the model -------------------------------------------------------------------------------------------------------

def tensor(*key, shape):
    return np.random.default_rng([91, *key]).normal(scale=0.3, size=shape).astype(np.float32)


def expert(layer, index):
    return tensor(1, layer, index, shape=(WIDTH, WIDTH))


def routes(layer, x):
    return sorted(int(e) for e in np.argsort(tensor(2, layer, shape=(EXPERTS[layer], WIDTH)) @ x)[-2:])


def history_blocks(layer, position):
    """The newest block and a few older ones, chosen by position."""
    newest = position // BLOCK
    return sorted({newest, *(int(b) for b in np.random.default_rng([layer, position]).integers(0, newest + 1, OLDER))})


def layer_step(layer, position, x, read_block, read_expert):
    """One row through one layer. How history and experts are read is up to the caller."""
    rows = np.concatenate([read_block(b)[:position + 1 - b * BLOCK] for b in history_blocks(layer, position)])
    x = np.tanh(x + (rows @ x) @ rows / np.float32(len(rows))).astype(np.float32)
    for index in routes(layer, x):
        x = (x + read_expert(index) @ x).astype(np.float32)
    return np.tanh(x).astype(np.float32)


EMBEDDING, HEAD = tensor(3, shape=(VOCAB, WIDTH)), tensor(4, shape=(WIDTH, VOCAB))


def reference(ids):
    """All score rows of one sequence, without any of the shared infrastructure."""
    history, out = np.zeros((LAYERS, CONTEXT, WIDTH), np.float32), []
    for position, token in enumerate(ids):
        x = EMBEDDING[token]
        for layer in range(LAYERS):
            history[layer, position] = x
            x = layer_step(layer, position, x, lambda b: history[layer, b * BLOCK:(b + 1) * BLOCK],
                           lambda e: expert(layer, e))
        out.append(x @ HEAD)
    return np.array(out)


# --- the adapter: what a recipe supplies -----------------------------------------------------------------------------

def floats(buffer, offset, count):
    return np.frombuffer(buffer.handle, np.float32, count, offset)


class ToyStage:
    packed_rows = SEQUENCES

    def __init__(self, first, stop, endpoint, memory, pool, head, reads):
        self.first, self.stop, self.endpoint, self.head, self.pool = first, stop, endpoint, head, pool
        layers, block = range(first, stop), BLOCK * ROW
        geometry = Geometry(len(layers), BLOCK, ROW, CONTEXT // BLOCK)
        kv = SEQUENCES * len(layers) * WINDOW * block + CHUNK * block
        total = sum(EXPERTS[layer] for layer in layers)
        name = f"toy:{first}"
        history, experts = memory.reserve([Claim(name, "history", pool, kv), Claim(name, "experts", pool, STAGING * EXPERT)])
        experts.grow(total * EXPERT)                # every expert resident until the history needs the room
        self.kv = SparseKV(geometry, endpoint=endpoint, sequences=SEQUENCES, window_blocks=WINDOW, cache_blocks=CHUNK,
                           chunk_blocks=CHUNK, max_selected=OLDER, host_buffer=HostBuffer, device_account=history)
        self.experts = ExpertResidency(
            [LayerExperts(layer, EXPERTS[layer], EXPERT) for layer in layers], endpoint=endpoint, host_buffer=HostBuffer,
            slots={layer: EXPERTS[layer] for layer in layers}, staging_slots=STAGING, ram_blocks=total,
            device_account=experts, chunk_slots=2)

        def read(layer, index, out):
            reads[layer, index] += 1
            out[:] = np.frombuffer(expert(layer, index).tobytes(), np.uint8)
        self.experts.load(read)
        self.arbiter = Arbiter(memory)
        self.arbiter.register("history", SparseKVBudget(self.kv, history, limit_blocks=999, seconds_per_byte=1e-7), history)
        self.arbiter.register("experts", ExpertBudget(self.experts, experts, seconds_per_byte=1e-9), experts)
        self.moved = Counter()

    def reset(self, slot):
        self.kv.reset(slot)
        self.balance()

    def balance(self):
        for region, change in self.arbiter.balance(self.pool).items():
            self.moved[region, "grew" if change > 0 else "shrank"] += bool(change)

    def _layer(self, slot, layer, position, x):
        local = layer - self.first
        buffer, offset = self.kv.append_target(slot, local, 1)
        floats(buffer, offset, WIDTH)[:] = x
        self.kv.commit(slot, local, 1)
        selection = self.kv.select(slot, local, history_blocks(layer, position))
        blocks = {}
        for place in selection.locations.values():
            self.endpoint.wait(place.ticket)
            blocks[place.block] = floats(place.buffer, place.offset, BLOCK * WIDTH).reshape(BLOCK, WIDTH).copy()
        selection.done()

        def read_expert(index):
            for batch in self.experts.batches(layer, [index]):
                place = batch.locations[index]
                self.endpoint.wait(place.ticket)
                weights = floats(place.buffer, place.offset, WIDTH * WIDTH).reshape(WIDTH, WIDTH).copy()
                batch.done()
            return weights
        return layer_step(layer, position, x, blocks.__getitem__, read_expert)

    def _rows(self, slots, ids, positions, incoming, outgoing, outputs):
        rows = EMBEDDING[list(ids)].copy() if incoming is None else floats(incoming, 0, len(ids) * WIDTH).reshape(-1, WIDTH).copy()
        for layer in range(self.first, self.stop):
            for i, (slot, position) in enumerate(zip(slots, positions)):
                rows[i] = self._layer(slot, layer, position, rows[i])
        self.balance()                              # a step boundary: nothing reads experts or history now
        if outgoing is None:
            return list(self.head.rows(rows, outputs)) if outputs else []
        floats(outgoing, 0, rows.size)[:] = rows.reshape(-1)

    def run(self, slot, ids, start, incoming, outgoing, outputs):
        return self._rows([slot] * len(ids), ids, range(start, start + len(ids)), incoming, outgoing, list(outputs))

    def run_packed(self, slots, ids, positions, incoming, outgoing, greedy):
        scores = self._rows(slots, ids, positions, incoming, outgoing, range(len(ids)))
        return [int(row.argmax()) for row in scores] if greedy and scores is not None else scores

    def close(self):
        self.kv.close()
        self.experts.close()


def demand():
    window = SEQUENCES * WINDOW * BLOCK * ROW
    return LayerDemand((window,) * LAYERS, tuple(n * EXPERT for n in EXPERTS), first=EMBEDDING.nbytes, last=HEAD.nbytes,
                       every=CHUNK * BLOCK * ROW + STAGING * EXPERT)


def build(cuts, devices, spare=0):
    """Stages over simulated cards, each with just the memory its experts and shortest history need, plus ``spare``."""
    stops, reads = [*cuts, LAYERS], Counter()
    endpoints = {name: FakeEndpoint(name) for name in dict.fromkeys(devices)}
    limits = dict.fromkeys(endpoints, spare)
    for device, first, stop in zip(devices, [0, *cuts], stops):
        limits[device] += (sum(demand().fixed[first:stop]) + sum(demand().experts[first:stop]) + demand().every)
    memory = MemoryManager(1 << 20, limits)
    head = DistributedHead(partition_rows("layers", stops, VOCAB), [lambda x, a, b: x @ HEAD[:, a:b]] * len(stops))
    kernels = [ToyStage(first, stop, endpoints[device], memory, device, head, reads)
               for device, first, stop in zip(devices, [0, *cuts], stops)]
    stages = [ChainStage(StageSpec(device, kernel.first, kernel.stop), kernel, FORMAT, FORMAT, endpoints[device])
              for device, kernel in zip(devices, kernels)]
    bridge = ChainBridge(stages, LAYERS, max_rows=ROWS, handoff=lambda a, b, size: Handoff(a, b, size, pinned=True))

    def close():
        bridge.close()
        for kernel in kernels:
            kernel.close()
        head.close()
    execution = PackedStagedExecution(stages, bridge, None, capacity=SEQUENCES, context_size=CONTEXT, batch_size=ROWS,
                                      vocabulary=VOCAB, min_prefill=2, close=close)
    return execution, kernels, memory, reads


def step(execution, slots, ids, positions, outputs):
    batch = ExecutionBatch(ids, positions, slots, outputs)
    return np.asarray(execution.execute_batch(batch, mode="default").scores)


# --- checks ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("cuts,devices", [([3], "ab"), ([2, 4], "abc"), ([2, 4], "aba"), ([1, 2, 3, 4, 5], "abcabc")])
def test_a_model_unlike_qwen4_runs_on_the_shared_infrastructure_under_memory_pressure(cuts, devices):
    texts = [[int(t) for t in np.random.default_rng([7, i]).integers(0, VOCAB, 80)] for i in range(SEQUENCES)]
    expected = [reference(text) for text in texts]
    execution, kernels, memory, reads = build(cuts, devices)
    loaded = Counter(reads)
    for _ in range(2):                                              # the second round reuses the sequence slots
        assert execution.reserve(SEQUENCES) == list(range(SEQUENCES))
        starts = [50, 41, 33]
        for slot, start in enumerate(starts):
            for first in range(0, start, ROWS):
                at = range(first, min(first + ROWS, start))
                got = step(execution, [slot] * len(at), [texts[slot][i] for i in at], list(at), [int(i == start - 1) for i in at])
            assert np.array_equal(got[-1], expected[slot][start - 1])
        for i in range(25):                                         # sequences of different lengths in one step
            order = [2, 0, 1] if i % 2 else [0, 1, 2]
            got = step(execution, order, [texts[s][starts[s] + i] for s in order], [starts[s] + i for s in order], [1] * 3)
            assert np.array_equal(got, [expected[s][starts[s] + i] for s in order])
        execution.release(list(range(SEQUENCES)))
    assert all(pool.allocated <= pool.reserved <= pool.limit for pool in memory.pools.values())
    assert reads == loaded and set(reads) == {(layer, e) for layer in range(LAYERS) for e in range(EXPERTS[layer])}
    for kernel in kernels:
        assert kernel.experts.coverage()["missing"] == 0
        assert not kernel.arbiter.failures
    moved = sum((kernel.moved for kernel in kernels), Counter())
    assert moved["history", "grew"] and moved["experts", "shrank"]      # the long histories displaced experts
    assert moved["history", "shrank"] and moved["experts", "grew"]      # and gave the room back
    assert sum(kernel.experts.statistics["staged"] for kernel in kernels)
    execution.close()
    assert all(pool.allocated == 0 for key, pool in memory.pools.items() if key != "host")


def test_its_layers_are_placed_by_the_same_planner():
    need = demand()
    card = lambda name, layers: CardOffer(name, "cuda", sum(need.fixed[:layers]) + sum(need.experts[:layers]) + need.every
                                          + need.first + need.last)
    choice = split_layers(need, [card("a", 4), card("b", 3)], ram=1 << 20)
    assert choice.experts == "device" and [s.stop_layer for s in choice.stages][-1] == LAYERS
    assert all(stage.missing == 0 for stage in choice.stages)
    execution, *_ = build([choice.stages[0].stop_layer], [stage.card.device_uuid for stage in choice.stages])
    execution.reserve(1)
    ids = [5, 9, 11]
    assert np.array_equal(step(execution, [0] * 3, ids, [0, 1, 2], [0, 0, 1])[-1], reference(ids)[-1])
    execution.close()
