"""Routing traces for every implementation of the expert residency policy.

A trace is a list of steps, and a step is a list of `Route`s. `play` runs one through the Python reference while it models the
staging slots of a backend, and returns the routes with the slot each miss was served from, and every transition the reference
made. An implementation under test gets the same routes and slots and must report the same transitions. Nothing here knows a
model: the geometry comes from the caller.
"""
import json
import random

from shifter.recipes.types.memory.residency import NOT_RESIDENT, Residency, Route


def stable(rng, layers, experts, steps, width):
    """The same popular experts throughout, with a cold tail."""
    hot = [rng.sample(range(experts), min(experts, 3 * width)) for _ in range(layers)]
    return [[Route(l, rng.choice(hot[l]) if rng.random() < 0.9 else rng.randrange(experts)) for l in range(layers) for _ in range(width)]
            for _ in range(steps)]


def abrupt(rng, layers, experts, steps, width):
    """Popularity changes completely every 25 steps."""
    out = []
    for _ in range(0, steps, 25):
        out += stable(rng, layers, experts, 25, width)
    return out[:steps]


def cyclic(rng, layers, experts, steps, width):
    """Each step asks for the next experts in turn, so every cache smaller than the cycle keeps missing."""
    return [[Route(l, (t * width + k) % experts) for l in range(layers) for k in range(width)] for t in range(steps)]


def ties(rng, layers, experts, steps, width):
    """Whole groups are routed together, so their heat is always equal."""
    groups = experts // width
    return [[Route(l, g * width + k) for l in range(layers) for g in [rng.randrange(groups)] for k in range(width)] for _ in range(steps)]


def windows(rng, layers, experts, steps, width):
    """Verification windows: 1 to 8 rows that share experts. The rows past the accepted ones were drafted wrongly and route at random."""
    out = []
    hot = [rng.sample(range(experts), min(experts, 3 * width)) for _ in range(layers)]
    for _ in range(steps):
        rows, accepted = rng.randint(1, 8), rng.randint(1, 8)
        out.append([Route(l, rng.choice(hot[l]) if row < accepted else rng.randrange(experts))
                    for row in range(rows) for l in range(layers) for _ in range(width)])
    return out


def sparse(rng, layers, experts, steps, width):
    """Few experts a visit: the same ones but for one at random, so most residents are unused until no heat is left."""
    hot = [rng.sample(range(experts), width - 1) for _ in range(layers)]
    return [[Route(l, e) for l in range(layers) for e in (*hot[l], rng.randrange(experts))] for _ in range(steps)]


SCENARIOS = {f.__name__: f for f in (stable, abrupt, cyclic, ties, windows, sparse)}


def recorded(path, layers, experts, *, most=None):
    """Steps recorded by a served run: one JSON row [kind, tokens, [[layer * experts + expert, count], ...]] per line."""
    out = []
    with open(path) as file:
        for line in file:
            if line.startswith("[") and (most is None or len(out) < most):
                rows = [Route(*divmod(i, experts), count) for i, count in json.loads(line)[2] if i < layers * experts]
                if rows:
                    out.append(rows)
    return out


class Staging:
    """The staging slots of a backend: each step loads its misses there in order, and what does not fit is served in parts, so only
    the last part still lies there when the step ends."""

    def __init__(self, policy, slots):
        self.policy, self.slots = policy, slots
        self.free = [self.tail(layer) for layer in range(policy.geometry.layers)]

    def tail(self, layer):
        first = self.policy.capacity[layer] + self.policy.grants.spares
        return list(range(first, first + self.slots))

    def load(self, routes):
        """`routes` with the staging slot of each miss."""
        p, at = self.policy, {}
        for layer in {r.layer for r in routes}:
            missing = []
            for r in routes:
                if r.layer == layer and p.slot[p.index(layer, r.expert)] == NOT_RESIDENT and r.expert not in missing:
                    missing.append(r.expert)
            if self.slots and p.capacity[layer]:
                last = (len(missing) - 1) // self.slots * self.slots if missing else 0
                at.update({(layer, e): self.free[layer][k] for k, e in enumerate(missing[last:])})
        return [r._replace(staged=at.get((r.layer, r.expert), -1)) for r in routes]

    def admit(self, admission):
        row = self.free[admission.layer]
        row[row.index(admission.slot)] = admission.victim_slot


def check_placement(policy, staging=None):
    """Every expert is in VRAM or RAM, every slot has one use, and the grant holds unless only sole copies are left."""
    g, used = policy.geometry, 0
    for layer in range(g.layers):
        rows = range(layer * g.experts, (layer + 1) * g.experts)
        slots = [policy.slot[i] for i in rows if policy.slot[i] != NOT_RESIDENT]
        others = staging.free[layer] if staging else []
        moving = [s.slot for s in policy.pending if s.layer == layer]
        if policy.capacity[layer]:
            assert sorted(slots + policy.spare[layer] + others + moving) == list(
                range(policy.capacity[layer] + policy.grants.spares + len(others)))
        assert all(policy.ram[i] or policy.slot[i] != NOT_RESIDENT for i in rows)
        used += policy.capacity[layer] and (policy.capacity[layer] + policy.grants.spares) * g.layer_bytes[layer]
    evictable = any(s != NOT_RESIDENT and policy.ram[i] and policy.capacity[i // g.experts] > 1 for i, s in enumerate(policy.slot))
    assert used <= policy.grants.device_bytes or not evictable


def play(geometry, grants, parameters, seed, steps, ram_bytes=0, ram_block=0, staging=0, policy=Residency):
    """(steps with staging slots, transitions, policy). An int among the steps is a new byte grant."""
    p = policy(geometry, grants, parameters)
    p.seed(seed[1], seed[0])
    line = lambda *fields: " ".join(map(str, fields))  # noqa: E731
    out = [line("fill", *q[1:4]) for q in p.fill()]
    if ram_bytes:
        out += [line("ram", l, *kept) for l, kept in enumerate(p.plan_ram(ram_bytes, ram_block))]
    slots, played = Staging(p, staging), []
    for rows in steps:
        if isinstance(rows, int):
            while p.busy():
                out += [line("pub", *q) for q in p.publish_all()]
            moves = p.resize(rows)
            out += [line("move", *m) for m in moves]
            for layer in {m[0] for m in moves}:
                slots.free[layer] = slots.tail(layer)
            played.append(rows)
        else:
            published = p.begin_step()                      # a backend stages against the directory it publishes
            rows = slots.load(rows)
            r = p.end_step(rows)
            played.append(rows)
            out.append(line("step", r.step, r.hits, r.misses))
            out += [line("pub", *q) for q in published]
            out += [line("adm", *a) for a in r.admitted]
            out += [line("iss", *s) for s in r.issued]
            for a in r.admitted:
                slots.admit(a)
        check_placement(p, slots)
    return played, out, p


def write(path, geometry, grants, parameters, seed, steps, ram_bytes=0, ram_block=0):
    """The text form that tests/native/residency_policy.cpp replays."""
    p, line = parameters, lambda *fields: " ".join(map(str, fields))  # noqa: E731
    lines = [line("G", geometry.layers, geometry.experts, grants.device_bytes, grants.max_slots, grants.spares),
             line("B", *geometry.layer_bytes),
             line("P", p.keep, p.margin, p.budget_bytes, p.hysteresis, p.lag, p.seed_tokens, int(p.ram_victims), int(p.exchange)),
             line("R", ram_bytes, ram_block), line("seed", seed[0]), *(line("r", *r[:3]) for r in seed[1]), "fill"]
    for rows in steps:
        lines += [line("grant", rows)] if isinstance(rows, int) else ["step", *(line("r", *r) for r in rows), "end"]
    path.write_text("\n".join(lines) + "\n")


def random_seed(rng, layers, experts, tokens=200):
    return tokens, [Route(rng.randrange(layers), rng.randrange(experts), rng.randrange(1, 40)) for _ in range(50 * layers)]


def rng(value):
    return random.Random(value)
