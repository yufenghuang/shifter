"""One stage of each engine: its program with the rows that enter and leave it."""
import numpy as np

from shifter.recipes.types.memory.cache_arbitration import RESIDENT, ArbitratedStage
from shifter.recipes.types.memory.offload import POOL_COUNTERS
from shifter.recipes.types.native_runtime import native_module


class SyclStage(ArbitratedStage):
    """A stage of the SYCL engine. `programs.py` lists what it asks of the program."""

    final = False               # its rows are scored
    head_tensor = "lm_head.weight"
    drafter = None              # a draft block behind this stage: it reads the final rows of every step

    def __init__(self, placement, prepared, prefill_width):
        self.placement = placement
        self.program = prepared.execution.program
        self.diagnostics = prepared.execution
        self.prepared = prepared
        self.partial = False
        self.prefill_width = prefill_width
        self.prefill_workspace_pending = bool(self.program.weights.expert_bytes)

    def prepare_partial(self):
        # Reserve wide prompt scratch before committing resident expert slots.
        p = self.program
        p.weights.prepare_partial(p.prefill_workspace_bytes(self.prefill_width) + p.slots * p.slot_bytes(p.capacity))
        self.prefill_workspace_pending = False
        self.partial = True

    def arbitrate(self, interval, cache_regions):
        """Let the shared arbiter divide the planned caches. Only once they are planned."""
        from shifter.recipes.types.memory.cache_arbitration import CacheArbitration

        if not self.program.weights.expert_bytes:
            self.no_loans = RESIDENT
            return
        regions = cache_regions(self.program.weights, self.program.slots)
        self.arbitration = CacheArbitration(regions, regions.envelope, interval, regions.extend,
                                            self.prepared.execution.device_account)

    def reserve_decode_cache(self, prefill_bytes):
        p = self.program
        p.weights.allocate_decode_cache(prefill_bytes + p.slots * p.slot_bytes(p.capacity))
        self.prefill_workspace_pending = False

    def reset(self, slot=0):
        self.program.reset(slot)

    def attach_media(self, slot, media):
        self.program.attach_media(slot, media)

    def run(self, ids, start, outputs, row, greedy, slot=0):
        p = self.program
        # Decode of offloaded experts uses the VRAM cache and its exchange only on the packed path (_slot_list).
        packed = len(ids) == 1 and bool(p.weights.cpu_expert_layers)
        if row is None:                                 # the first stage: it returns its rows, or scores where it is also the last
            if packed:
                return p.advance_slots([slot], ids, greedy=greedy or not self.final)
            return p.advance(ids, scored_positions=outputs, greedy=greedy, slot=slot)
        with p._lock:
            if p._failed or p.positions[slot] != start or start + len(ids) > p.capacity:
                raise RuntimeError("invalid residual stage frontier")
            if not packed and not greedy and hasattr(p, "native_rows"):       # the engine's own prefill of a layer range
                p._slot, p._slot_list = slot, ()
                native = p.native_rows(slot, ids, start, row, outputs)
                if native is not None:
                    return native
            if self.drafter is not None:
                self.drafter.entering([slot], [ids], [start])
            result = self._from_rows(ids, outputs, row, greedy, slot, (slot,) if packed else ())
            if self.drafter is not None:
                self.drafter.ran(False)
            return result

    def run_packed(self, slots, ids, positions, row, greedy):
        """One token for each of several sequences."""
        p = self.program
        if row is None:
            return p.advance_slots(slots, ids, greedy=greedy or not self.final)
        with p._lock:
            if (p._failed or len(set(slots)) != len(slots) or max(positions) >= p.capacity
                    or [p.positions[slot] for slot in slots] != list(positions)):
                raise RuntimeError("invalid residual stage frontier")
            p.weights.allocate_decode_cache(p.DECODE_WORKSPACE_BYTES + p.slots * p.slot_bytes(p.capacity))
            if self.drafter is not None:
                self.drafter.entering(slots, [[token] for token in ids], positions)
            result = self._from_rows(ids, tuple(range(len(ids))) if self.final else (), row, greedy, slots[0], tuple(slots))
            if self.drafter is not None:
                self.drafter.ran(False)
            return result

    def verify(self, slots, windows, positions, row, greedy=False, trees=()):
        """Equal windows of several sequences, with a snapshot of the recurrent state after every row. Returns the rows,
        or on the final stage their scores or, with ``greedy``, their best tokens. ``trees``: as in `verify_windows_scored`."""
        p = self.program
        if row is None:
            return p.verify_windows_scored(slots, windows, greedy=greedy or not self.final, trees=trees)
        width = len(windows[0])
        with p._lock:
            if (p._failed or len(set(slots)) != len(slots) or max(positions) + width > p.capacity
                    or [p.positions[slot] for slot in slots] != list(positions)):
                raise RuntimeError("invalid residual stage frontier")
            p.arm_snapshots(True)
            p._verify_slots = tuple(slots) if len(slots) > 1 else ()
            try:
                ids = [token for window in windows for token in window]
                if self.drafter is not None:
                    self.drafter.entering(slots, windows, positions)
                with p.trees(trees), p.wide_step(len(ids)):
                    rows = self._from_rows(ids, tuple(range(len(ids))) if self.final else (), row, greedy or not self.final, slots[0], ())
                for slot, start in zip(slots, positions):
                    p.positions[slot] = start + width
                if self.drafter is not None:
                    self.drafter.ran(True)
                return rows
            finally:
                p._verify_slots = ()
                p.arm_snapshots(False)

    def _from_rows(self, ids, outputs, row, greedy, slot, packed):
        p = self.program
        p._slot, p._slot_list = slot, packed

        def enter(device, rows):
            if row.dtype != np.uint16:
                device.write_rows(rows[0], row)
            elif len(rows) > 8 and getattr(p, "LINEAR_BF16_ROWS", False):       # the device widens them
                device.write_rows(rows[8], row.view(np.float32))
                device.convert_residual(rows[0], rows[8], False)
            else:
                device.write_rows(rows[0], (row.astype(np.uint32) << 16).view(np.float32))

        try:
            _, result = p._run(len(ids), enter, outputs, greedy, tap=self.drafter is not None)
        finally:
            p._slot_list = ()
        for each in packed or (slot,):
            p.positions[each] += 1 if packed else len(ids)
        p._failed = False
        return result

    def memory_statistics(self):
        stats = self.prepared.memory_statistics()       # includes the pool's counters under partial placement
        if self.arbitration is not None:
            stats = {**stats, "arbitration": self.arbitration.record()}
        return stats


class NativeStage(ArbitratedStage):
    """A stage of the native engine, on its CUDA or its HIP build. `programs.py` lists what it asks of the program."""

    final = False                   # its rows are scored

    def __init__(self, placement, prepared, set_media=None):
        self.set_media = set_media
        self.placement, self.native = placement, native_module(placement.backend)
        self.program = prepared.execution.program
        self.diagnostics = prepared.execution
        self.arbitration = prepared.execution.arbitration    # the shared arbiter over this stage's caches, or None
        if not prepared.execution.program.experts_tiered:
            self.no_loans = RESIDENT
        self.prepared = prepared
        self.partial = False
        self.speculative = False        # it verifies windows, so its ordinary steps take one row at a time
        self.external_drafts = False    # and another program proposes them

    def prepare_partial(self):
        try:
            self.program._prepare_partial_layer()
        except RuntimeError as error:
            placed = self.placement
            raise RuntimeError(f"stage on {placed.device_uuid}, layers {placed.first_layer}-{placed.stop_layer - 1}: "
                               f"{error}") from error
        self.partial = True

    def reset(self, slot=0):
        self.program.reset(slot)
        if self.set_media is not None:
            self.set_media(self.program, slot, None)

    def attach_media(self, slot, media):
        if self.set_media is None:
            raise ValueError("this model takes no images")
        self.set_media(self.program, slot, media)

    def attach(self, width, elements, final, stack):
        p = self.program
        self.final = final
        rows = p._allocate_stage_rows(width * elements * 2)
        p._set_stage_rows(rows)
        stack.callback(p._set_stage_rows, None)
        self.view = p._stage_row_view(rows).reshape(width, elements)     # BF16 bits, pinned
        if final:
            p._set_layer_split(self.placement.first_layer)

    def memory_statistics(self):
        budget = self.program._allocation_budget
        stats = {"device_bytes": budget.device_used, "overhead_bytes": budget.overhead,
                 "host_bytes": budget.host_used, "device_limit_bytes": budget.device_limit,
                 "host_limit_bytes": budget.host_limit, "device_buffer_limit_bytes": budget.device_limit,
                 "device_buffer_live_bytes": budget.device_used, "device_buffer_peak_bytes": budget.device_peak}
        if self.program.kv_streamed:
            names = ("kv_cache_hits", "kv_cache_fills", "kv_uncached_reads", "kv_resolves")
            stats.update(zip(names, self.program._kv_cache_counters()))
        if self.partial:
            stats.update(zip(POOL_COUNTERS, self.program._partial_layer_statistics()))
        if self.partial or self.program.experts_tiered:
            swaps, hits, misses = self.program._residency_counters()
            replay = self.program._expert_replay_counters()
            if self.partial or hits or misses:      # the GPU's own replacement of experts (tiered, no host policy) is not counted
                stats.update(residency_swaps=swaps, residency_hits=hits, residency_misses=misses,
                             expert_stage_bytes=replay[5], cpu_expert_routes=replay[6])
        if self.arbitration is not None:
            stats["arbitration"] = self.arbitration.record()
        return stats
