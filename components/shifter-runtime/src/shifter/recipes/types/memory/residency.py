"""Reference implementation of the shared expert placement policy (design.md 7.1, offloading.md A4, A8, A10).

Every backend evaluates the same rules: `regions/shared/experts/policy.h` holds the decision functions, which device
planners call directly, and `recipes/shared/native/common/residency_policy.h` the host side. This module is the
independent reference: given a routing trace, the grants and the parameters it produces the cache transitions that
every backend must reproduce exactly, so it favours plain loops over speed and shares no code with them.

Scope of one decision. Capacity is decided globally and replacement is decided per layer, because the slot kernels of
all primaries address a layer's slots relative to that layer's own buffer.
- `fill` ranks every expert of every layer by heat and takes the hottest within the byte grant, so a hot layer holds
  more experts than a cold one. Equal heat goes by rank within the layer, then by layer.
- `step` replaces experts inside a layer.

The rules, in the order they run at each step t:
1. Publish. A swap decided at step b becomes visible to step b + lag. Its victim stays mapped, and so stays readable,
   until then. The victim's slot then becomes the layer's spare.
2. Classify. A route is a hit when its expert is published-resident at the start of the step.
3. Observe. The layer's visit clock advances. Every distinct expert it routed gains one HEAT_ONE, however many rows
   selected it and whichever worker computes it. Heat keeps `keep`/65536 per visit, in integer arithmetic only.
4. Admit. A miss whose weights lie in a staging slot keeps that slot, and its victim's slot becomes the staging slot.
   The hottest miss is paired with the coldest idle resident, the next with the next, while the miss is hotter by more
   than `margin`. Idle: not routed in this step and in no swap. The victim must have another copy.
5. Swap. A miss that still has no slot needs a copy: at most one per layer and step (its one spare), when it gains more
   than the calibrated hysteresis, pairs ordered by gain within the byte budget of the boundary.

Exchange (partial regime). A victim that has no RAM place cannot simply be dropped, so its swap takes two boundaries.
At the first the incoming expert becomes visible in the spare slot and gives up its RAM block; the victim stays
resident while its bytes are copied into that block. At the second, `lag` steps later, the victim leaves its slot. Each
expert has a valid copy throughout, and no buffer beyond the layer's spare slot is needed.

Decisions depend only on the routing history, the grants and the parameters, never on when a copy or a worker
finishes: a backend that is late waits at the boundary.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, NamedTuple

HEAT_ONE = 1 << 20          # one visit that routed the expert, in heat units
NOT_RESIDENT = -1


class Geometry(NamedTuple):
    layers: int
    experts: int
    layer_bytes: tuple[int, ...]     # bytes of one expert in each layer


class Grants(NamedTuple):
    """What the engine's plan gives the policy."""
    device_bytes: int                # bytes of resident experts, spare slots included
    max_slots: int                   # most resident experts of a layer (kernel and descriptor limits)
    spares: int = 1                  # spare slots per layer: swaps in flight
    layer_limits: tuple[int, ...] = ()  # per-layer maxima once planes exist (empty: max_slots everywhere)


@dataclass(frozen=True)
class Parameters:
    keep: int = 55706                # share of heat kept per visit of the layer, of 65536 (0.85)
    margin: int = 0                  # heat a staged miss must have beyond its victim
    budget_bytes: int = 8 << 20      # most bytes promoted at one boundary
    hysteresis: int = 2 * HEAT_ONE   # heat units a swap must gain: calibrated swap cost over miss cost
    lag: int = 2                     # steps between a decision and its publication
    seed_tokens: int = 512           # prompt tail whose routes seed the heat
    ram_victims: bool = False        # only evict an expert that has a RAM place (partial regime, decision D1)
    exchange: bool = False           # with ram_victims: a VRAM-only victim may move into the incoming expert's RAM block


class Route(NamedTuple):
    layer: int
    expert: int
    count: int = 1                   # rows of the window that selected it
    staged: int = -1                 # the staging slot that holds its weights after the step


class Admission(NamedTuple):
    layer: int
    expert: int
    slot: int                        # the staging slot it was served from and now keeps
    victim: int
    victim_slot: int                 # now a staging slot


class Swap(NamedTuple):
    step: int                        # step whose routes decided it
    due: int                         # step at whose start it becomes visible
    layer: int
    expert: int                      # incoming
    slot: int                        # destination: the layer's spare when decided
    victim: int                      # outgoing expert
    victim_slot: int


REPLACE, PROMOTE, DEMOTE = range(3)


class Publication(NamedTuple):
    """REPLACE: the incoming expert is visible and the victim is gone. An exchange publishes PROMOTE (the incoming
    expert is visible; start copying the victim into its RAM block) and later DEMOTE (the victim leaves its slot)."""
    step: int                        # step at whose start the map changes; -1 for the initial fill
    layer: int
    expert: int
    slot: int
    victim: int                      # -1 for the initial fill
    victim_slot: int
    kind: int = REPLACE


class StepRecord(NamedTuple):
    step: int
    hits: int                        # routes served from published slots
    misses: int
    published: tuple[Publication, ...]
    admitted: tuple[Admission, ...]
    issued: tuple[Swap, ...]


def decayed(heat: int, age: int, keep: int) -> int:
    """`heat` after `age` visits. The power is taken by squaring, each product cut to 16 fraction bits: every
    implementation must cut in the same places."""
    while age and heat:
        if age & 1:
            heat = heat * keep >> 16
        keep = keep * keep >> 16
        age >>= 1
    return heat


class Residency:
    def __init__(self, geometry: Geometry, grants: Grants, parameters: Parameters = Parameters()):
        self.geometry, self.grants, self.parameters = geometry, grants, parameters
        if (min(geometry.layers, geometry.experts, grants.spares) <= 0 or len(geometry.layer_bytes) != geometry.layers
                or len(grants.layer_limits) not in (0, geometry.layers)):
            raise ValueError("invalid expert residency geometry")
        n = geometry.layers * geometry.experts
        self.heat = [0] * n
        self.last = [0] * n                      # the visit of its layer that `heat` belongs to
        self.visits = [0] * geometry.layers
        self.slot = [NOT_RESIDENT] * n           # published slot of each expert
        self.capacity = [0] * geometry.layers    # resident slots of each layer, spare excluded
        self.ram = [True] * n                    # whether the expert has a RAM place (all do until plan_ram)
        self.spare: list[list[int]] = [[] for _ in range(geometry.layers)]
        self.pending: list[Swap] = []
        self.leaving: list[Swap] = []            # exchanges whose victim is on its way to RAM; `due` is its end
        self.pending_in: set[int] = set()
        self.pending_out: set[int] = set()
        self.step_index = 0

    def _check(self, routes: Iterable[Route]) -> None:
        """A route outside the geometry would count for another layer's expert, so nothing of the step is applied."""
        g = self.geometry
        if any(not (0 <= r.layer < g.layers and 0 <= r.expert < g.experts) for r in routes):
            raise ValueError("invalid expert route")

    # -- identity -------------------------------------------------------------------------------------------
    def index(self, layer: int, expert: int) -> int:
        return layer * self.geometry.experts + expert

    def unindex(self, i: int) -> tuple[int, int]:
        return divmod(i, self.geometry.experts)

    def score(self, i: int) -> int:
        return decayed(self.heat[i], self.visits[i // self.geometry.experts] - self.last[i], self.parameters.keep)

    def hotness(self, i: int) -> tuple[int, int, int]:
        """Sort key, hottest first: at equal heat the expert routed last, then the lower number."""
        return -self.score(i), self.visits[i // self.geometry.experts] - self.last[i], i

    def coldness(self, i: int) -> tuple[int, int, int]:
        """Sort key, first to leave first: at equal heat the expert unused for longest, then the lower number."""
        return self.score(i), self.last[i] - self.visits[i // self.geometry.experts], i

    # -- seeding and fill -----------------------------------------------------------------------------------
    def seed(self, routes: Iterable[Route], tokens: int) -> None:
        """Heat from the routes of a prompt's last `tokens` tokens: what each expert would hold in decode if every visit
        routed it with that probability."""
        routes = list(routes)
        self._check(routes)
        tokens = max(1, min(tokens, self.parameters.seed_tokens))
        most = (HEAT_ONE << 16) // (65536 - self.parameters.keep)
        total: dict[int, int] = {}
        for r in routes:
            i = self.index(r.layer, r.expert)
            total[i] = total.get(i, 0) + r.count
        for i, count in total.items():
            self.heat[i] = min(most, count * most // tokens)

    def _flat_prior(self) -> None:
        """A layer the prompt never routed through (a backend may skip a layer's prefill work) takes the mean heat of
        the observed layers for every expert, so the ranking gives it an average share instead of nothing."""
        g = self.geometry
        seen = [any(self.heat[l * g.experts:(l + 1) * g.experts]) for l in range(g.layers)]
        if all(seen) or not any(seen):
            return
        total = sum(self.heat[l * g.experts + e] for l in range(g.layers) if seen[l] for e in range(g.experts))
        mean = total // (sum(seen) * g.experts)
        for l in range(g.layers):
            if not seen[l]:
                for e in range(g.experts):
                    self.heat[l * g.experts + e] = mean

    def ranking(self) -> list[int]:
        """Every expert, hottest first; equal heat by rank within the layer, then by layer. A short prompt leaves most
        experts without heat, and this spreads the rest of the grant over all layers."""
        g, order = self.geometry, []
        for layer in range(g.layers):
            rows = sorted(range(layer * g.experts, (layer + 1) * g.experts), key=self.hotness)
            order += [(-self.score(i), rank, i) for rank, i in enumerate(rows)]
        return [i for _, _, i in sorted(order)]

    def fill(self) -> list[Publication]:
        """Choose each layer's capacity and residents from the global ranking. Published before step 0."""
        g = self.geometry
        self._flat_prior()
        used = 0
        chosen: list[list[int]] = [[] for _ in range(g.layers)]
        for i in self.ranking():
            layer, expert = self.unindex(i)
            size = g.layer_bytes[layer]
            first = not chosen[layer]
            extra = size * self.grants.spares if first else 0       # a layer's spares are charged with its first expert
            limit = self.grants.layer_limits[layer] if self.grants.layer_limits else self.grants.max_slots
            if len(chosen[layer]) >= limit or used + size + extra > self.grants.device_bytes:
                continue
            chosen[layer].append(expert)
            used += size + extra
        out = []
        for layer, experts in enumerate(chosen):
            self.capacity[layer] = len(experts)
            for slot, expert in enumerate(experts):          # slots follow rank, so every backend numbers them alike
                self.slot[self.index(layer, expert)] = slot
                out.append(Publication(-1, layer, expert, slot, -1, -1))
            if experts:
                self.spare[layer] = list(range(len(experts), len(experts) + self.grants.spares))
        return out

    def plan_ram(self, ram_bytes: int, block_bytes: int = 0) -> list[list[int]]:
        """After fill: the experts each layer keeps in RAM, ascending by expert id. Everything the VRAM set lacks comes
        first, hottest first; spare RAM then duplicates the coldest VRAM entries, so their demotion is free. RAM is a pool
        of equal blocks when `block_bytes` is given (every expert then costs one block), else of the layer's own bytes."""
        g = self.geometry
        order = self.ranking()
        absent = [i for i in order if self.slot[i] == NOT_RESIDENT]
        present = [i for i in reversed(order) if self.slot[i] != NOT_RESIDENT]
        kept = [[] for _ in range(g.layers)]
        used = 0
        for i in absent + present:
            layer, expert = self.unindex(i)
            size = block_bytes or g.layer_bytes[layer]
            if used + size > ram_bytes:
                continue
            kept[layer].append(expert)
            used += size
        self.ram = [False] * len(self.heat)
        for layer, experts in enumerate(kept):
            experts.sort()
            for e in experts:
                self.ram[self.index(layer, e)] = True
        return kept

    # -- another grant ----------------------------------------------------------------------------------------
    def busy(self) -> bool:
        return bool(self.pending or self.leaving)

    def publish_all(self) -> tuple[Publication, ...]:
        """The backend is idle and every copy has finished: publish now. An exchange needs two calls."""
        self.leaving = [s._replace(due=self.step_index) for s in self.leaving]
        self.pending = [s._replace(due=self.step_index) for s in self.pending]
        return self.begin_step()

    def resize(self, device_bytes: int) -> list[tuple[int, int, int, int]]:
        """Another grant while serving: the coldest residents that also have a RAM copy leave (each layer keeps one), or
        the hottest others join. Returns (layer, expert, old slot or -1, slot) of every resident of a changed layer."""
        if self.busy():
            raise RuntimeError("a resize needs every swap published")
        g, spares = self.geometry, self.grants.spares
        self.grants = self.grants._replace(device_bytes=device_bytes)
        used = sum(size * (n + spares) for size, n in zip(g.layer_bytes, self.capacity) if n)
        before, joins = list(self.capacity), set()
        for i in reversed(self.ranking()):
            layer, _ = self.unindex(i)
            if used > device_bytes and self.slot[i] != NOT_RESIDENT and self.ram[i] and self.capacity[layer] > 1:
                self.slot[i] = NOT_RESIDENT
                self.capacity[layer] -= 1
                used -= g.layer_bytes[layer]
        if before == self.capacity:
            for i in self.ranking():
                layer, _ = self.unindex(i)
                if (self.slot[i] == NOT_RESIDENT and self.ram[i] and 0 < self.capacity[layer] < self.grants.max_slots
                        and used + g.layer_bytes[layer] <= device_bytes):
                    joins.add(i)
                    self.capacity[layer] += 1
                    used += g.layer_bytes[layer]
        moves = []
        for layer, capacity in enumerate(self.capacity):
            if capacity == before[layer]:
                continue
            rows = range(layer * g.experts, (layer + 1) * g.experts)
            free = sorted(set(range(capacity)) - {self.slot[i] for i in rows})
            for i in rows:
                old = self.slot[i]
                if old == NOT_RESIDENT and i not in joins:
                    continue
                if old == NOT_RESIDENT or old >= capacity:
                    self.slot[i] = free.pop(0)
                moves.append((layer, i - rows[0], old, self.slot[i]))
            self.spare[layer] = list(range(capacity, capacity + spares))
        return moves

    # -- one step -------------------------------------------------------------------------------------------
    def begin_step(self) -> tuple[Publication, ...]:
        """Swaps due now become visible. A backend applies them before it launches the step."""
        return tuple(self._publish(self.step_index))

    def end_step(self, routes: Iterable[Route]) -> StepRecord:
        """Classify and count the routes the finished step selected, then decide swaps."""
        t = self.step_index
        routes = list(routes)
        self._check(routes)
        hits = misses = 0
        for r in routes:
            if self.slot[self.index(r.layer, r.expert)] != NOT_RESIDENT:
                hits += r.count
            else:
                misses += r.count
        for layer in {r.layer for r in routes}:
            self.visits[layer] += 1
        for i in {self.index(r.layer, r.expert) for r in routes}:
            self.heat[i] = self.score(i) + HEAT_ONE
            self.last[i] = self.visits[i // self.geometry.experts]
        admitted = self._admit(routes)
        issued = self._replace(t, routes)
        self.step_index += 1
        return StepRecord(t, hits, misses, (), tuple(admitted), tuple(issued))

    def step(self, routes: Iterable[Route]) -> StepRecord:
        published = self.begin_step()
        return self.end_step(routes)._replace(published=published)

    def _publish(self, t: int) -> list[Publication]:
        out = []
        for s in [s for s in self.leaving if s.due <= t]:
            victim = self.index(s.layer, s.victim)
            self.slot[victim] = NOT_RESIDENT
            self.ram[victim] = True
            self.pending_out.discard(victim)
            self.spare[s.layer].append(s.victim_slot)
            out.append(Publication(t, s.layer, s.expert, s.slot, s.victim, s.victim_slot, DEMOTE))
        self.leaving = [s for s in self.leaving if s.due > t]
        due = [s for s in self.pending if s.due <= t]
        self.pending = [s for s in self.pending if s.due > t]
        for s in due:
            incoming, victim = self.index(s.layer, s.expert), self.index(s.layer, s.victim)
            self.slot[incoming] = s.slot
            if self.parameters.ram_victims and not self.ram[victim]:
                self.ram[incoming] = False                 # its block now receives the victim
                self.pending_in.discard(incoming)
                self.leaving.append(s._replace(due=t + self.parameters.lag))
                out.append(Publication(t, s.layer, s.expert, s.slot, s.victim, s.victim_slot, PROMOTE))
                continue
            self.slot[victim] = NOT_RESIDENT
            self.pending_in.discard(incoming)
            self.pending_out.discard(victim)
            self.spare[s.layer].append(s.victim_slot)
            out.append(Publication(t, s.layer, s.expert, s.slot, s.victim, s.victim_slot))
        return out

    def _admit(self, routes: list[Route]) -> list[Admission]:
        p, g, out = self.parameters, self.geometry, []
        routed = {self.index(r.layer, r.expert) for r in routes}
        staged = {self.index(r.layer, r.expert): r.staged for r in sorted(routes, key=lambda r: r.staged)}
        for layer in range(g.layers):
            rows = range(layer * g.experts, (layer + 1) * g.experts)
            misses = [i for i in rows if staged.get(i, -1) >= 0 and self.slot[i] == NOT_RESIDENT and i not in self.pending_in
                      and (self.ram[i] or not p.ram_victims)]
            idle = [i for i in rows if self.slot[i] != NOT_RESIDENT and i not in routed and i not in self.pending_out
                    and (self.ram[i] or not p.ram_victims)]
            misses.sort(key=self.hotness)
            idle.sort(key=self.coldness)
            for incoming, victim in zip(misses, idle):
                if self.score(incoming) <= self.score(victim) + p.margin:
                    break
                out.append(Admission(layer, incoming - rows[0], staged[incoming], victim - rows[0], self.slot[victim]))
                self.slot[incoming], self.slot[victim] = staged[incoming], NOT_RESIDENT
        return out

    def _replace(self, t: int, routes: list[Route]) -> list[Swap]:
        p, g = self.parameters, self.geometry
        routed = {self.index(r.layer, r.expert) for r in routes}
        pairs = []                                        # (gain, layer, incoming, victim)
        for layer in range(g.layers):
            if not self.spare[layer]:
                continue
            lo = layer * g.experts
            wanted = [i for i in routed if lo <= i < lo + g.experts and self.slot[i] == NOT_RESIDENT and i not in self.pending_in
                      and (self.ram[i] or not p.ram_victims)]     # an expert only the file holds waits for the next fill
            if not wanted:
                continue
            resident = [i for i in range(lo, lo + g.experts)
                        if self.slot[i] != NOT_RESIDENT and i not in self.pending_out and i not in routed
                        and (self.ram[i] or not p.ram_victims or p.exchange)]
            wanted.sort(key=self.hotness)
            resident.sort(key=self.coldness)
            incoming, victim = wanted[0], (resident[0] if resident else None)
            if victim is None or self.score(incoming) - self.score(victim) <= p.hysteresis:
                continue
            pairs.append((self.score(incoming) - self.score(victim), layer, incoming, victim))
        pairs.sort(key=lambda x: (-x[0], x[1]))
        issued, spent = [], 0
        for gain, layer, incoming, victim in pairs:
            size = g.layer_bytes[layer]
            if spent + size > p.budget_bytes and issued:
                break
            spent += size
            slot = self.spare[layer].pop(0)
            self.pending_in.add(incoming)
            self.pending_out.add(victim)
            swap = Swap(t, t + p.lag, layer, incoming % g.experts, slot, victim % g.experts, self.slot[victim])
            self.pending.append(swap)
            issued.append(swap)
        return issued
