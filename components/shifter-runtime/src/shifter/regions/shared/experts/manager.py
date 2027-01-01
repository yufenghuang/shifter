"""Shared expert residency: where each routed expert lives, and every move between tiers.

Each expert of a layer is RAM-only, VRAM-only or duplicated. A batch gets a device location for
every expert it routed to: its persistent slot, or a staging slot filled from RAM. Staging leaves
the persistent placement unchanged, so execution never depends on the placement policy.

Four moves change placement, each at a safe boundary of its layer, and each keeps a valid copy of
both experts at every instant:

``staged``    RAM-only miss served from scratch (not a move; counted)
``promote``   upload into a free persistent slot
``replace``   upload over a duplicated expert, whose RAM copy stays
``exchange``  download a VRAM-only expert to host scratch, upload the incoming one into its slot,
              then keep the outgoing bytes in the incoming expert's RAM block

A move whose upload fails or times out leaves its slot quarantined: its contents are unknown, so it
belongs to no expert, both experts keep valid RAM copies, and misses are staged as usual. The next
boundary finishes the upload if it landed late, or issues it again. Until then no other move runs.

Persistent slots are allocated in chunks, so a layer's capacity can grow and shrink at a boundary.
Shrinking never drops the only copy of an expert.

The manager decides nothing about ranking: a policy proposes (incoming, victim) pairs. Transfers,
endpoints, host buffers and memory accounts are supplied by the caller.
"""
from __future__ import annotations

from dataclasses import dataclass, field

FREE = -1
QUARANTINED = -2          # a slot whose last upload is not confirmed; it belongs to no expert


@dataclass(frozen=True)
class LayerExperts:
    layer: int
    experts: int
    expert_bytes: int      # packed size of one expert, the unit of every transfer


class CoverageError(RuntimeError):
    """The two tiers cannot hold every expert once after scratch is reserved."""


@dataclass
class Location:
    expert: int
    buffer: object         # device buffer of the expert's bytes
    offset: int
    staged: bool
    ticket: int = 0        # upload to wait for on the manager's endpoint; 0 if already resident


@dataclass
class Batch:
    """Experts of one layer that fit the staging slots at once. Call :meth:`done` after the last read."""

    manager: "ExpertResidency"
    layer: int
    locations: dict = field(default_factory=dict)   # expert -> Location
    open: bool = True

    def done(self):
        if self.open:
            self.manager._retire(self)      # raises on a timeout; the batch stays open for a retry
            self.open = False


class _Layer:
    def __init__(self, spec, slots):
        self.spec = spec
        self.slot_of = [FREE] * spec.experts       # expert -> persistent slot
        self.block_of = [FREE] * spec.experts      # expert -> RAM block
        self.owner = [FREE] * slots                # slot -> expert
        self.chunks: list = []                     # (device buffer, slots in it); slots number consecutively
        self.readers = 0

    def at(self, slot):
        """The buffer and byte offset of a persistent slot."""
        for buffer, count in self.chunks:
            if slot < count:
                return buffer, slot * self.spec.expert_bytes
            slot -= count
        raise IndexError("no such slot")


@dataclass
class _Move:
    """An upload into a quarantined slot, not yet confirmed."""

    layer: int
    slot: int
    incoming: int
    victim: int | None     # set for an exchange: the scratch block then holds its only copy
    kind: str
    ticket: int = 0        # 0: never submitted


class FrequencyPolicy:
    """Default policy: decayed routing counts. Promote into free slots; otherwise displace the
    coldest resident expert only when the newcomer is hotter by ``margin``, preferring a duplicated
    victim because its eviction needs no download. Deterministic for a given routing history."""

    def __init__(self, decay=0.9, margin=2.0, moves_per_boundary=1):
        self.decay, self.margin, self.moves_per_boundary = decay, margin, moves_per_boundary
        self.heat: dict = {}

    def observe(self, layer, counts):
        heat = self.heat.setdefault(layer, {})
        for expert in heat:
            heat[expert] *= self.decay
        for expert, count in counts.items():
            heat[expert] = heat.get(expert, 0.0) + count

    def propose(self, layer, resident, absent, duplicated, free_slots):
        """Return up to ``moves_per_boundary`` pairs (incoming, victim or None for a free slot)."""
        heat = self.heat.get(layer, {})
        wanted = sorted((e for e in absent if heat.get(e, 0) > 0), key=lambda e: (-heat[e], e))
        victims = sorted(resident, key=lambda e: (e not in duplicated, heat.get(e, 0), e))
        moves = []
        for incoming in wanted[:self.moves_per_boundary]:
            if free_slots:
                moves.append((incoming, None))
                free_slots -= 1
                continue
            victim = next((v for v in victims if heat[incoming] > heat.get(v, 0) + self.margin), None)
            if victim is None:
                continue
            victims.remove(victim)
            moves.append((incoming, victim))
        return moves


class ExpertResidency:
    def __init__(self, layers, *, endpoint, host_buffer, slots: dict, staging_slots: int, ram_blocks: int,
                 policy=None, device_account=None, timeout=30.0, chunk_slots=8):
        """``slots`` gives each layer's persistent slot count; ``host_buffer(size)`` makes a host buffer.
        ``ram_blocks`` is the persistent RAM capacity in blocks of the largest expert; one more block is
        always reserved as exchange scratch."""
        self.specs = {spec.layer: spec for spec in layers}
        if not self.specs or staging_slots < 1 or ram_blocks < 0:
            raise ValueError("expert residency needs layers, at least one staging slot and a RAM capacity")
        total = sum(spec.experts for spec in self.specs.values())
        resident = sum(min(slots.get(layer, 0), spec.experts) for layer, spec in self.specs.items())
        if ram_blocks + resident < total:
            raise CoverageError(f"{total} experts do not fit {resident} VRAM slots and {ram_blocks} RAM blocks")
        self.endpoint, self.policy, self.timeout = endpoint, policy or FrequencyPolicy(), timeout
        self.block_bytes = max(spec.expert_bytes for spec in self.specs.values())
        self.ram_blocks, self.staging_slots = ram_blocks, staging_slots
        self.chunk_slots = max(1, chunk_slots)
        self.layers = {layer: _Layer(spec, min(slots.get(layer, 0), spec.experts)) for layer, spec in self.specs.items()}
        self.statistics = dict.fromkeys(("hits", "staged", "promotions", "replacements", "exchanges",
                                         "uploaded_bytes", "downloaded_bytes"), 0)
        self.host = self.staging = None
        self.loaded = False
        self._account = device_account
        self._host_buffer = host_buffer
        self._free_blocks = list(range(ram_blocks - 1, -1, -1))
        self._staging_busy = False
        self._pending: _Move | None = None

    # --- loading -----------------------------------------------------------
    def load(self, read, order=None):
        """Place every expert once. ``read(layer, expert, out)`` fills ``out`` from the model file.
        ``order`` ranks (layer, expert) pairs hottest first: the hottest take VRAM slots, and RAM
        duplicates the coldest of those if it has room left. No file is read after this returns."""
        self.host = self._host_buffer((self.ram_blocks + 1) * self.block_bytes)
        self.endpoint.register(self.host)
        self.staging = self.endpoint.alloc(self.staging_slots * self.block_bytes, self._account)
        for state in self.layers.values():
            for start in range(0, len(state.owner), self.chunk_slots):
                self._chunk(state, min(self.chunk_slots, len(state.owner) - start))
        order = list(order or ((layer, e) for e in range(max(s.experts for s in self.specs.values()))
                               for layer, spec in self.specs.items() if e < spec.experts))
        if len(order) != len(set(order)) or len(order) != sum(s.experts for s in self.specs.values()):
            raise ValueError("the placement order must name every expert once")
        vram, ram = [], []
        free = {layer: len(state.owner) for layer, state in self.layers.items()}
        for layer, expert in order:
            if free[layer]:
                free[layer] -= 1
                vram.append((layer, expert))
            else:
                ram.append((layer, expert))
        for layer, expert in ram:
            block = self._free_blocks.pop()
            read(layer, expert, self._view(block, self.specs[layer].expert_bytes))
            self.layers[layer].block_of[expert] = block
        scratch = self.ram_blocks
        for layer, expert in vram:
            state = self.layers[layer]
            slot = state.owner.index(FREE)
            read(layer, expert, self._view(scratch, state.spec.expert_bytes))
            self._put(scratch, state, slot)
            state.owner[slot], state.slot_of[expert] = expert, slot
        for layer, expert in reversed(vram):                  # spare RAM: duplicate the coldest residents
            if not self._free_blocks:
                break
            block = self._free_blocks.pop()
            read(layer, expert, self._view(block, self.specs[layer].expert_bytes))
            self.layers[layer].block_of[expert] = block
        self.loaded = True

    def _chunk(self, state, slots):
        state.chunks.append((self.endpoint.alloc(slots * state.spec.expert_bytes, self._account), slots))

    def _view(self, block, size):
        return self.host.array[block * self.block_bytes:block * self.block_bytes + size]

    def _put(self, block, state, slot):
        size = state.spec.expert_bytes
        ticket = self.endpoint.upload(self.host, block * self.block_bytes, *state.at(slot), size)
        self.endpoint.wait(ticket, self.timeout)
        self.statistics["uploaded_bytes"] += size

    # --- queries -----------------------------------------------------------
    def placement(self, layer, expert) -> str:
        state = self.layers[layer]
        in_vram, in_ram = state.slot_of[expert] != FREE, state.block_of[expert] != FREE
        if in_vram and in_ram:
            return "duplicated"
        if in_vram or in_ram:
            return "vram" if in_vram else "ram"
        return "missing"

    def coverage(self) -> dict:
        counts = dict.fromkeys(("vram", "ram", "duplicated", "missing"), 0)
        for layer, state in self.layers.items():
            for expert in range(state.spec.experts):
                counts[self.placement(layer, expert)] += 1
        return counts

    # --- execution ---------------------------------------------------------
    def batches(self, layer, routed):
        """Yield batches covering every routed expert once. Misses beyond the staging slots go to later
        batches; each batch must be done before the next is requested."""
        if not self.loaded:
            raise RuntimeError("experts are not loaded")
        state = self.layers[layer]
        experts = list(dict.fromkeys(int(e) for e in routed))
        if any(e < 0 or e >= state.spec.experts for e in experts):
            raise ValueError(f"layer {layer} has no such expert")
        resident = [e for e in experts if state.slot_of[e] != FREE]
        misses = [e for e in experts if state.slot_of[e] == FREE]
        first = True
        while first or misses:
            if self._staging_busy:
                raise RuntimeError("the previous batch still reads the staging slots")
            batch = Batch(self, layer)
            size = state.spec.expert_bytes
            if first:
                for expert in resident:
                    batch.locations[expert] = Location(expert, *state.at(state.slot_of[expert]), False)
                self.statistics["hits"] += len(resident)
            wave, misses = misses[:self.staging_slots], misses[self.staging_slots:]
            for index, expert in enumerate(wave):
                offset = index * self.block_bytes
                ticket = self.endpoint.upload(self.host, state.block_of[expert] * self.block_bytes,
                                              self.staging, offset, size)
                batch.locations[expert] = Location(expert, self.staging, offset, True, ticket)
            self.statistics["staged"] += len(wave)
            self.statistics["uploaded_bytes"] += len(wave) * size
            self._staging_busy = bool(wave)
            state.readers += 1
            first = False
            yield batch
            if batch.open:
                raise RuntimeError("call done() on a batch before asking for the next")

    def _retire(self, batch):
        staged = [location.ticket for location in batch.locations.values() if location.staged]
        if staged:
            self.endpoint.wait(max(staged), self.timeout)    # an unused upload must land before reuse
            self._staging_busy = False
        self.layers[batch.layer].readers -= 1

    # --- placement changes -------------------------------------------------
    def rebalance(self, layer, counts) -> list:
        """At a boundary with no readers: record the routing counts and apply the policy's moves."""
        self.policy.observe(layer, counts)
        state = self.layers[layer]
        if state.readers or not self.recover():
            return []
        experts = range(state.spec.experts)
        resident = [e for e in experts if state.slot_of[e] != FREE]
        moves = self.policy.propose(
            layer, resident, [e for e in experts if state.slot_of[e] == FREE],
            {e for e in resident if state.block_of[e] != FREE}, state.owner.count(FREE))
        return [self.move(layer, incoming, victim) for incoming, victim in moves]

    def move(self, layer, incoming, victim=None) -> str:
        state = self.layers[layer]
        if state.readers:
            raise RuntimeError(f"layer {layer} has live readers")
        if not self.recover():
            raise RuntimeError("an earlier move is still completing")
        if state.slot_of[incoming] != FREE:
            raise ValueError(f"expert {incoming} is already resident")
        if victim is None:
            slot = state.owner.index(FREE)          # raises if the layer has no free slot
            kind = "promote"                        # the RAM copy stays until its block is needed
        else:
            slot = state.slot_of[victim]
            if slot == FREE:
                raise ValueError(f"expert {victim} is not resident")
            kind = "replace" if state.block_of[victim] != FREE else "exchange"
        if kind == "exchange":
            # Until this download is confirmed the slot stays the victim's: nothing has touched it.
            size, scratch = state.spec.expert_bytes, self.ram_blocks
            self.endpoint.wait(self.endpoint.download(*state.at(slot), self.host, scratch * self.block_bytes, size),
                               self.timeout)
            self.statistics["downloaded_bytes"] += size
            state.block_of[victim] = scratch        # its valid copy, whatever happens to the slot
        if victim is not None:
            state.slot_of[victim] = FREE
        state.owner[slot] = QUARANTINED
        self._pending = _Move(layer, slot, incoming, victim if kind == "exchange" else None, kind)
        self._submit()
        self.endpoint.wait(self._pending.ticket, self.timeout)
        self._publish()
        return kind

    def _submit(self):
        move = self._pending
        state = self.layers[move.layer]
        size = state.spec.expert_bytes
        move.ticket = self.endpoint.upload(self.host, state.block_of[move.incoming] * self.block_bytes,
                                           *state.at(move.slot), size)
        self.statistics["uploaded_bytes"] += size

    def _publish(self):
        """The slot verifiably holds the incoming expert. Only now may either RAM copy change."""
        move, self._pending = self._pending, None
        state = self.layers[move.layer]
        state.owner[move.slot], state.slot_of[move.incoming] = move.incoming, move.slot
        if move.victim is not None:
            size, block = state.spec.expert_bytes, state.block_of[move.incoming]
            self._view(block, size)[:] = self._view(self.ram_blocks, size)
            state.block_of[move.victim], state.block_of[move.incoming] = block, FREE
        self.statistics[{"promote": "promotions", "replace": "replacements", "exchange": "exchanges"}[move.kind]] += 1

    def recover(self) -> bool:
        """Finish an interrupted move if it can be finished now. False while its copy is still running;
        raises if the endpoint has failed, because then no device contents can be trusted."""
        if self._pending is None:
            return True
        if not self._pending.ticket:
            self._submit()                          # never submitted, or unknown: write the slot again
        if not self.endpoint.done(self._pending.ticket):
            return False
        self._publish()
        return True

    # --- resizing ----------------------------------------------------------
    def add_slots(self, layer) -> int:
        """Allocate one more chunk of persistent slots; promotion fills them. Returns bytes added."""
        state = self.layers[layer]
        slots = min(self.chunk_slots, state.spec.experts - len(state.owner))
        if slots <= 0:
            return 0
        self._chunk(state, slots)
        state.owner.extend([FREE] * slots)
        return slots * state.spec.expert_bytes

    def releasable(self, layer) -> int:
        """Bytes the layer's last chunk would return now; 0 if releasing it would lose an expert."""
        state = self.layers[layer]
        if state.readers or not state.chunks or QUARANTINED in state.owner:
            return 0
        slots = state.chunks[-1][1]
        only_copy = sum(e >= 0 and state.block_of[e] == FREE for e in state.owner[-slots:])
        return slots * state.spec.expert_bytes if only_copy <= len(self._free_blocks) else 0

    def releasable_total(self) -> int:
        """Bytes all layers could return, releasing chunks one after another into free RAM blocks."""
        blocks, total = len(self._free_blocks), 0
        for state in self.layers.values():
            end = len(state.owner)
            for _, slots in reversed(state.chunks):
                only_copy = sum(e >= 0 and state.block_of[e] == FREE for e in state.owner[end - slots:end])
                if state.readers or QUARANTINED in state.owner or only_copy > blocks:
                    break
                blocks -= only_copy
                total += slots * state.spec.expert_bytes
                end -= slots
        return total

    def release_chunk(self, layer) -> int:
        """Free the layer's last chunk after its experts have RAM copies. Returns bytes freed."""
        freed = self.releasable(layer)
        if not freed:
            return 0
        state = self.layers[layer]
        buffer, slots = state.chunks[-1]
        size = state.spec.expert_bytes
        first = len(state.owner) - slots
        for slot in range(first, len(state.owner)):
            expert = state.owner[slot]
            if expert == FREE:
                continue
            if state.block_of[expert] == FREE:
                block = self._free_blocks[-1]
                self.endpoint.wait(self.endpoint.download(*state.at(slot), self.host,
                                                          block * self.block_bytes, size), self.timeout)
                self.statistics["downloaded_bytes"] += size
                state.block_of[expert] = self._free_blocks.pop()
            state.slot_of[expert] = FREE
            state.owner[slot] = FREE
        del state.owner[first:]
        state.chunks.pop()
        buffer.free()
        return freed

    def drop_duplicates(self, layer=None) -> int:
        """Release RAM copies of resident experts (host pressure). Returns blocks freed."""
        freed = 0
        for key, state in self.layers.items():
            if layer is not None and key != layer:
                continue
            for expert in range(state.spec.experts):
                if state.slot_of[expert] != FREE and state.block_of[expert] != FREE:
                    self._free_blocks.append(state.block_of[expert])
                    state.block_of[expert] = FREE
                    freed += 1
        return freed

    def close(self):
        if self.endpoint is None:
            return
        self.endpoint.drain()
        for state in self.layers.values():
            while state.chunks:
                state.chunks[-1][0].free()          # forgotten only after it is really free
                state.chunks.pop()
        if self.staging is not None:
            self.staging.free()
        if self.host is not None:
            self.host.close()
        self.endpoint, self.loaded = None, False
