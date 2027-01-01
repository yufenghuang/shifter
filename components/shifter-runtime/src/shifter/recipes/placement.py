"""Automatic layer splits: which cards run which layers, from the recipe's memory demand and the cards present.

The result is an ordinary list of stages, so a user can print it, edit it and use it as an explicit split. The
planner knows no model and no vendor. Speeds come from the profile, else from this machine's records (see
runtime/calibration.py); unless every card has one, all cards count as equally fast.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import cache
from itertools import accumulate

GIB, MIB = 1 << 30, 1 << 20
BACKENDS = {"nvidia": ("cuda", "cuda"), "amd": ("hip", "hip"), "intel": ("sycl", "level_zero")}  # stage, discovery
HEADROOM = 512 * MIB            # of a card's free memory: driver structures and allocation rounding
POOL_SLACK = 512 * MIB          # of a bounded expert pool: room to exchange experts
POOL_LEAST = 256 * MIB          # of that: what the pool itself uses, for reading the file and in rounding
RESIDENT_CHUNKS = (4096, 2048, 1024)
QUICK_CHUNK, LEAST_CHUNK = 2048, 1024     # pieces of 1,024 tokens cost a prompt a fifth of its speed (RTX 4090), pieces of 128 most of it


def resident_chunks(width, least=0):
    """The prompt chunks to try, in this order, before any expert leaves VRAM: the plan's own, then narrower ones, whose workspace is smaller. On one
    card and on several."""
    return (width, *(chunk for chunk in RESIDENT_CHUNKS if least <= chunk < width)) if width >= RESIDENT_CHUNKS[-1] else ()


class NoRoom(ValueError):
    """The GPUs are too small for what the settings ask."""


@dataclass(frozen=True)
class StageNeeds:
    """What the stages of one engine hold on their card beside the weights. The engine declares it, from the same functions that
    size its memory when it prepares, so that a planned stage is one it can prepare."""

    state: tuple[int, ...]      # per layer, for all sequences: KV, recurrent state and what undoes a step
    workspace: int              # of the widest step, with the headroom the engine keeps free
    staging: int = 0            # more of it when experts come from RAM
    layer_staging: tuple[int, ...] = ()         # the same per layer: room in which no expert stays
    pool_blocks: tuple[int, ...] = ()           # bytes of one expert of each layer in a RAM pool of equal blocks
    drafts: int = 0             # more for a last stage that drafts, beside the drafter's weights


@dataclass(frozen=True)
class LayerDemand:
    """Device bytes of a model, layer by layer. ``fixed`` cannot move; ``experts`` may be served from RAM."""

    fixed: tuple[int, ...]
    experts: tuple[int, ...]
    state: dict = field(default_factory=dict)   # engine -> what its layers hold beside ``fixed``, layer by layer
    first: int = 0              # beside the first layer: embeddings and other inputs
    last: int = 0               # beside the last layer: the final norm and the LM head
    head: int = 0               # of ``last``: the LM head, if a stage loads only the rows that it scores. A head that every stage loads is in ``every``
    every: int = 0              # each stage's working memory
    workspace: dict = field(default_factory=dict)       # engine -> what its stages reserve beside that
    staging: dict = field(default_factory=dict)         # engine -> more of it when experts come from RAM
    # engine -> the same for each layer: slots no expert stays in. A layer has as many slots as experts, so it also misses these.
    layer_staging: dict = field(default_factory=dict)
    pool_blocks: dict = field(default_factory=dict)     # engine -> bytes of one expert of each layer, if a pool holds equal blocks
    cache: int = 0              # the least room for experts a stage needs when it does not hold them all
    first_layers: int = 1       # the first stage must hold at least these layers
    host_per_stage: int = 0     # RAM a stage needs beside its experts
    host_resident: int | None = None    # the same for a stage whose experts are all in VRAM, if that is less
    last_state: dict = field(default_factory=dict)      # engine -> what its last stage holds for drafting, beside ``last``
    host_last: dict = field(default_factory=dict)       # engine -> more of it for a last stage of that engine
    host: tuple[int, ...] = ()  # RAM each layer needs beside its experts, e.g. for state kept there
    drafter: int = 0            # a drafter's memory: beside the last layer unless the profile names its card
    last_backends: tuple[str, ...] | None = None        # the engines that can run the last stage, if not all
    engines: tuple[str, ...] | None = None      # the engines that can run any stage here, if not all
    pools: bool = True          # stages can serve experts of which RAM holds only a part
    # The demand when every expert is in VRAM, by prompt chunk, in the order to try them; () if it is this one.
    resident: tuple[tuple[int, "LayerDemand"], ...] = ()

    def with_drafter_last(self):
        """This demand with the drafter beside the last layer."""
        return replace(self, last=self.last + self.drafter, resident=tuple((chunk, each.with_drafter_last()) for chunk, each in self.resident))

    def declared(self, needs):
        """This demand with what each engine declares: ``needs`` maps engines to their :class:`StageNeeds`."""
        def each(name):
            return {engine: getattr(need, name) for engine, need in needs.items() if getattr(need, name)}
        return replace(self, engines=tuple(needs), last_state=each("drafts"), **{name: each(name) for name in ("state", "workspace", "staging", "layer_staging", "pool_blocks")})


@dataclass(frozen=True)
class CardOffer:
    device_uuid: str
    backend: str
    bytes: int
    seconds: float = 1.0        # time of one layer relative to the other cards
    name: str = ""
    reserved: int = 0           # of bytes: held by something else than layers


@dataclass(frozen=True)
class StageChoice:
    card: CardOffer
    first_layer: int
    stop_layer: int
    missing: int                # expert bytes that do not fit beside the rest


@dataclass(frozen=True)
class SplitChoice:
    experts: str                # device, ram, or pools (every expert in VRAM or in a bounded RAM pool)
    stages: tuple[StageChoice, ...]
    rejected: dict = field(default_factory=dict)        # experts mode -> why it was not used
    alone: str = ""             # a card that could hold the whole model without a split
    speeds: str = ""            # where the cards' speeds come from
    chunk: int = 0              # the prompt chunk that keeps the experts in VRAM, if it had to be narrower than the plan's own


def _gib(size):
    return -(-size // GIB)


def partition_layers(weights, layers, first_layers=1):
    """Where each stage ends if the layers are divided in these proportions. Rounded cumulatively, like the rows of a divided head, so that
    the stages cover every layer; each keeps at least one layer, and the first one those it must hold."""
    weights = [Fraction(str(weight)) for weight in weights]
    total, count = sum(weights), len(weights)
    if not count or any(weight <= 0 for weight in weights):
        raise ValueError("a layer share must be more than zero: leave a GPU out that shall hold no layers")
    if first_layers + count - 1 > layers:
        raise ValueError(f"{layers} layers cannot be divided over {count} stages")
    stops, cumulative = [], 0
    for index, weight in enumerate(weights):
        cumulative += weight
        nearest = (2 * cumulative * layers + total) // (2 * total)
        least = stops[-1] + 1 if stops else max(1, first_layers)
        stops.append(int(min(max(nearest, least), layers - (count - 1 - index))))
    return stops


def head_share(setting, index, count, first, stop, layers):
    """The part of the vocabulary that a stage scores; with ``count`` None, for a split that has not chosen its cards yet, the most it can be."""
    if setting == "layers":
        return Fraction(stop - first, layers)
    if setting == "even":
        return Fraction(1, count or 2)
    if setting is None:
        return Fraction(stop == layers)
    weights = [Fraction(str(weight)) for weight in (setting["rows"] if isinstance(setting, dict) else setting)]
    return weights[index] / sum(weights)


def beside_experts(demand, backend, first, stop, share=None):
    """Bytes that layers ``first`` to ``stop`` need on a card of this engine beside their experts, wherever those are. ``share``: the part of the
    LM head that this stage scores (`head_share`); None: the last stage scores all of it."""
    rows = 0 if share is None else int(demand.head * share) - (demand.head if stop == len(demand.fixed) else 0)
    return rows + (demand.every + demand.workspace.get(backend, 0) + sum(demand.fixed[first:stop]) + sum(demand.state.get(backend, ())[first:stop])
            + (demand.first if first == 0 else 0) + (demand.last + demand.last_state.get(backend, 0) if stop == len(demand.fixed) else 0))


def expert_staging(demand, backend, first, stop):
    """What a stage that serves experts from RAM holds besides: working memory, and slots in which no expert stays."""
    return demand.staging.get(backend, 0), sum(demand.layer_staging.get(backend, ())[first:stop])


def _splits(demand, cards, experts, fewest=2, fixed=False, stops=None, head=None):
    """Every split worth considering over these cards in any order: ``(cost, host GiB, stages)`` of the complete ones, for
    each choice of cards and last card the cheapest one and any that needs less RAM. The cost is the expert traffic, then
    the time of the layers, then the number of cards.

    A stage keeps its most used experts, so its traffic grows faster than the bytes it misses: it counts as those
    bytes times the missing share. That spreads a shortage over the stages.

    ``fixed``: every card takes part, in the order given, and with ``stops`` its stage ends there. ``head``: how the LM head is divided.
    """
    fewest = len(cards) if fixed else fewest
    layers, count = len(demand.fixed), len(cards)
    held = [0, *accumulate(demand.experts)]
    host = [0, *accumulate(demand.host or (0,) * layers)]
    seconds = [round(card.seconds * 1e9) for card in cards]
    same = [next(j for j, other in enumerate(cards) if (other.backend, other.bytes, other.reserved, other.seconds)
                 == (card.backend, card.bytes, card.reserved, card.seconds)) for card in cards]

    @cache
    def stage(index, first, stop):
        card, all_experts = cards[index], held[stop] - held[first]
        if demand.engines is not None and card.backend not in demand.engines:
            return None
        room, most = card.bytes - card.reserved - beside_experts(
            demand, card.backend, first, stop, head_share(head, index, count if fixed else None, first, stop, layers)), all_experts
        if experts != "device":     # every stage of such a plan serves experts from RAM, one that could hold all of its own too
            working, staging = expert_staging(demand, card.backend, first, stop)
            room, most = min(room - working, all_experts) - staging, all_experts - staging
        if room < min(most, demand.cache):
            return None
        choice = StageChoice(card, first, stop, max(0, all_experts - room))
        if experts == "device" and choice.missing:
            return None
        ram = stage_ram(choice, demand, experts)
        return None if ram is None else (choice.missing * choice.missing // all_experts if choice.missing else 0, ram, choice)

    def keep(found):
        """Drop what costs no less than another split that needs no more RAM."""
        best = []
        for option in sorted(found, key=lambda option: option[:2]):
            if not best or option[1] < best[-1][1]:
                best.append(option)
        return best

    @cache
    def rest(used, first):
        """The ways to run the layers from ``first`` on cards outside ``used``, by last card and set of cards."""
        found = {}
        for index in range(count):
            # Of equal cards, the first unused one stands for all.
            if fixed and index != used.bit_count() or used >> index & 1 or any(same[other] == same[index] and not used >> other & 1 for other in range(index)):
                continue
            taken = used | 1 << index
            for stop in range(max(first + 1, demand.first_layers if first == 0 else 0), layers + 1):
                if stops and stop != stops[index]:
                    continue
                here = stage(index, first, stop)
                if here is None:
                    continue
                traffic, ram, choice = here
                time = (stop - first) * seconds[index]
                if stop < layers:
                    for key, tails in rest(taken, stop).items():
                        found.setdefault(key, []).extend(
                            ((traffic + cost[0], time + cost[1], 1 + cost[2]), ram + more, (choice, *stages))
                            for cost, more, stages in tails)
                elif demand.last_backends is None or choice.card.backend in demand.last_backends:
                    found.setdefault((taken, index), []).append(((traffic, time, 1), ram, (choice,)))
        return {key: keep(options) for key, options in found.items()}

    return {key: options for key, options in rest(0, 0).items() if key[0].bit_count() >= fewest}


def _best(demand, cards, experts, ram, **rules):
    """The best split whose RAM is granted, and the least RAM any split needs (None if none fits the cards)."""
    def ending(used):
        return max(i for i in range(len(cards)) if used >> i & 1
                   and (demand.last_backends is None or cards[i].backend in demand.last_backends))
    preferred, others, least = [], [], None
    for (used, last), options in _splits(demand, cards, experts, **rules).items():
        least = min([option[1] for option in options] + ([] if least is None else [least]))
        fitting = [option for option in options if option[1] * GIB <= ram]
        (preferred if last == ending(used) else others).extend(fitting)
    found = [min(options, key=lambda option: option[0]) for options in (preferred, others) if options]
    # Another card runs last only if nothing else fits, or if that is worth a GiB of traffic or one card less. The time of the
    # layers alone is no reason: the head, sampling and usually the drafter run beside the last one, and it does not count them.
    return (min(found, key=lambda option: (option[0][0] // GIB, option[0][2]))[2] if found else None), least


def _short_of_room(demand, cards, stops, head):
    """What the stages that end at ``stops`` lack on their cards with every expert in VRAM."""
    layers, short = len(demand.fixed), []
    for index, (card, first, stop) in enumerate(zip(cards, [0, *stops], stops)):
        need = beside_experts(demand, card.backend, first, stop, head_share(head, index, len(cards), first, stop, layers)) + sum(demand.experts[first:stop])
        if (missing := need - (card.bytes - card.reserved)) > 0:
            short.append(f"layers {first}-{stop - 1} need {missing / GIB:.1f} GiB more on {card.name or card.device_uuid}")
    return "; ".join(short)


def split_layers(demand, cards, ram, experts="auto", fixed=False, ratios=None, head=None):
    """Choose cards, their order, cuts and the expert mode. The fastest card runs last if it can, beside the LM head and
    sampling.

    All experts in VRAM on the fewest and fastest cards comes first: one token visits the stages in turn, so more
    cards do not make it faster. Otherwise every card helps to hold experts, with a full copy in RAM if it fits, and
    with bounded pools if VRAM and RAM hold the experts only together. Every order and cut is considered for each, with
    everything a stage needs, so a refusal means that no split fits.

    ``fixed``: every card runs a stage, in the order given. ``ratios`` are their relative numbers of layers; without them the layers go by the
    cards' memory if every expert fits in VRAM that way. ``head``: how the LM head is divided (`head_share`).
    """
    if len(cards) < 2:
        raise ValueError("an automatic layer split needs at least two cards")
    ordered = list(cards) if fixed else sorted(cards, key=lambda card: (-card.seconds, card.bytes))       # equal cards keep their order
    layers = len(demand.fixed)
    stops = partition_layers(ratios, layers, demand.first_layers) if ratios else None
    rules = {"fixed": fixed, "stops": stops, "head": head}
    if fixed and layers < len(cards):
        raise ValueError(f"{layers} layers cannot be divided over {len(cards)} stages")
    shares = [max(1, card.bytes - card.reserved) for card in ordered]
    first_rules = {**rules, "stops": partition_layers(shares, layers, demand.first_layers)} if fixed and not stops else rules
    rejected, total = {}, sum(demand.experts)
    granted = f"{ram / GIB:.1f} GiB is granted"
    if experts in ("auto", "device"):
        least = None
        for position, (chunk, resident) in enumerate(demand.resident or ((0, demand),)):
            stages, needed = _best(resident, ordered, "device", ram, **first_rules)
            if stages is None and first_rules is not rules:
                stages, needed = _best(resident, ordered, "device", ram, **rules)
            if stages is not None:
                alone = next((card.name or card.device_uuid for card in reversed(ordered)
                              if _splits(resident, [card], "device", fewest=1, head=head and [1])), "")
                return SplitChoice("device", stages, alone=alone, chunk=chunk if position else 0)
            least = min((size for size in (least, needed) if size is not None), default=None)
        if least is not None:
            rejected["device"] = f"the experts fit in VRAM, but the stages need {least} GiB of RAM for other data, {granted}"
            if experts == "device":
                raise NoRoom("no split keeps the experts in VRAM: " + rejected["device"])
    everything = _splits(replace(demand, host=(), host_per_stage=0, host_last={}), ordered, "ram", **rules)
    if not everything and rejected:
        raise NoRoom("no split fits: " + rejected["device"])
    if not everything:
        working = [demand.every + demand.cache + demand.workspace.get(card.backend, 0) + demand.staging.get(card.backend, 0) for card in ordered]
        raise NoRoom(("this division does not fit the cards: " if fixed else "no split fits the cards: ") + "; ".join(
            f"{card.name or card.device_uuid} offers {(card.bytes - card.reserved) / GIB:.1f} GiB" for card in ordered)
            + f"; the layers need {(sum(demand.fixed) + demand.first + demand.last) / GIB:.1f} GiB beside the experts"
            + (f" ({demand.drafter / GIB:.1f} GiB of it for the drafter)" if demand.drafter else "")
            + f" and each stage {min(working) / GIB:.1f} GiB more"
            + (f"; the last stage must run on {' or '.join(demand.last_backends)}" if demand.last_backends else ""))
    if experts in ("auto", "device") and not rejected:
        missing = min(sum(stage.missing for stage in option[2]) for options in everything.values() for option in options)
        rejected["device"] = stops and _short_of_room((demand.resident or ((0, demand),))[-1][1], ordered, stops, head) or f"{missing / GIB:.1f} GiB of experts do not fit in VRAM" + (
            f", nor do all of them with prompt chunks of {demand.resident[-1][0]}" if len(demand.resident) > 1 else "")
        if experts == "device":
            raise NoRoom("no split keeps the experts in VRAM: " + rejected["device"])
    stages, least = _best(demand, ordered, "ram", ram, **rules)
    if stages is not None:
        return SplitChoice("ram", stages, rejected)
    rejected["ram"] = f"a full copy of {total / GIB:.1f} GiB needs {least} GiB of RAM with the stages' own, {granted}"
    if not demand.pools:
        raise NoRoom(f"the experts do not fit: {rejected['ram']}, and bounded expert pools do not work with these settings")
    stages, least = _best(demand, ordered, "pools", ram, **rules)
    if stages is not None:
        return SplitChoice("pools", stages, rejected)
    raise NoRoom(f"VRAM and RAM together cannot hold the experts: {rejected['ram']}; " + (
        "no cut leaves a stage room to exchange experts with a bounded pool" if least is None else
        f"bounded pools need {least} GiB"))


def own_ram(stage, demand, experts=None):
    """Bytes of RAM a stage needs beside its experts."""
    every = demand.host_per_stage
    if experts == "device" and demand.host_resident is not None:
        every = demand.host_resident
    if stage.stop_layer == len(demand.fixed):
        every += demand.host_last.get(stage.card.backend, 0)
    return every + sum(demand.host[stage.first_layer:stage.stop_layer])


def _pooled(stage, demand):
    """RAM for the experts a stage misses. If its pool holds equal blocks, each is as large as the stage's largest expert, and
    the layers miss equally many."""
    sizes = demand.pool_blocks.get(stage.card.backend, ())[stage.first_layer:stage.stop_layer]
    if not sizes:
        return stage.missing
    return -(-(-(-stage.missing // sum(sizes)) * len(sizes) * max(sizes)) // MIB) * MIB        # a pool is whole MiB


def pool_bytes(stage, demand, grant=None):
    """RAM for the experts a stage cannot keep in VRAM, with room to exchange them; less room if the stage's whole ``grant``
    of RAM leaves less. A stage that keeps them all still exchanges through a small one. A pool is smaller than all the
    stage's experts: None if that leaves no such room."""
    held = sum(demand.experts[stage.first_layer:stage.stop_layer])
    missing = _pooled(stage, demand)
    least = missing + POOL_LEAST + (0 if missing else MIB)
    pool = min(missing + POOL_SLACK, held - 1, held if grant is None else grant - own_ram(stage, demand)) // MIB * MIB
    return pool if pool >= least // MIB * MIB else None


def stage_ram(stage, demand, experts):
    """Whole GiB of RAM a stage needs in this expert mode; None if it cannot run in it."""
    if experts == "device":
        return _gib(own_ram(stage, demand, experts))
    if experts != "pools":
        return _gib(sum(demand.experts[stage.first_layer:stage.stop_layer]) + own_ram(stage, demand))
    if pool_bytes(stage, demand) is None:
        return None
    need = _gib(_pooled(stage, demand) + POOL_LEAST + own_ram(stage, demand))
    return need if pool_bytes(stage, demand, need * GIB) is not None else need + 1


def share_ram(needs, total):
    """Whole GiB of RAM for each stage: what it needs, and an even part of what is left of ``total``."""
    spare, count = total - sum(needs), len(needs)
    if spare < 0:
        raise ValueError(f"the stages need {sum(needs)} GiB of RAM ({', '.join(map(str, needs))}), {total} GiB is granted")
    return [need + spare // count + (index < spare % count) for index, need in enumerate(needs)]


def explicit_grants(entries, stops, total, pools, resident, other_host, history=None):
    """GiB of RAM for stages whose profile gives none: even parts (beside bounded pools, ``other_host``), unless the prompt
    history that some stage keeps in RAM needs more than its part. Then each gets what it needs and shares the rest.
    ``history`` returns the recipe's `LayerDemand` if history is kept in RAM."""
    count = len(stops)
    if pools:
        even = [(pool + 1023) // 1024 + other_host for pool in pools]
    else:
        even = [total // count] * (count - 1) + [total // count + total % count]
    if history is None:
        return even
    demand = history()
    needs = []
    for index, (first, last) in enumerate(zip([0, *stops], stops)):
        stage = StageChoice(CardOffer(entries[index]["device_uuid"], entries[index]["backend"], 0), first, last, 0)
        experts = pools[index] * MIB if pools else 0 if resident else sum(demand.experts[first:last])
        needs.append(-(-(own_ram(stage, demand, "device" if resident else None) + experts) // GIB))
    if all(need <= part for need, part in zip(needs, even)):
        return even
    return share_ram(needs, total)


def offered_cards(entries, inventory, measured=None, reserves=None, unusable=None):
    """The cards a split may use: those the profile lists, or every discrete GPU with a backend. ``measured(view,
    backend)`` gives a layer's seconds on a card or None. The profile's numbers and measured ones are never mixed. ``unusable(backend, view)`` says why the installation does not run on a card."""
    if entries:
        named = [(inventory.resolve(entry["device_uuid"]), entry) for entry in entries]
    else:
        named = [(device, {}) for device in inventory if device.kind == "discrete"]
    cards, seconds = [], []
    for position, (device, entry) in enumerate(named):
        backend, api = BACKENDS.get(device.vendor, (None, None))
        if entry and any(device is other for other, _ in named[:position]):
            raise ValueError(f"layer_split.devices lists {device.name} ({device.key}) twice")
        view = device.view(api) if api else None
        if view is None or view.uuid is None:
            if entry:
                raise ValueError(f"{device.name} has no usable backend here ({', '.join(device.apis) or 'none'} present)")
            continue
        if why := unusable(backend, view) if unusable else "":
            if entry:
                raise ValueError(f"{device.name} ({device.pci or device.key}) cannot hold layers: {why}")
            continue
        free = device.free_bytes if device.free_bytes is not None else device.total_bytes - GIB
        # A limit is whole GiB and may name the whole card, but the driver or another program holds some of it: that part is no room for layers.
        usable = max(0, free - HEADROOM)
        limit = entry.get("vram_limit_gib")
        if limit is None:
            limit, taken = _gib(usable), _gib(usable) * GIB - usable
        else:
            taken = 0 if device.free_bytes is None else max(0, limit * GIB - device.free_bytes)
        taken += (reserves or {}).get(view.uuid, 0)
        cards.append(CardOffer(view.uuid, backend, limit * GIB, float(entry.get("layer_seconds") or 1.0), device.name, taken))
        seconds.append(measured(view, backend) if measured else None)
    if all(seconds) and not any(entry.get("layer_seconds") for _, entry in named):
        cards = [replace(card, seconds=value) for card, value in zip(cards, seconds)]
    return cards


def speed_source(cards, entries):
    if any(entry.get("layer_seconds") for entry in entries or ()):
        return "card speeds from the profile"
    if any(card.seconds != 1.0 for card in cards):
        return "measured layer times: " + ", ".join(f"{card.name} {card.seconds * 1e6:.0f} us" for card in cards)
    return "cards counted as equally fast, because not all of them are measured (tools/calibrate_cards.py)"


def automatic_split(demand, profile, inventory, measured=None, reserves=None, available=None, unusable=None):
    """The profile with explicit stages in place of ``layer_split.stages: auto``, and the choice behind them. ``available``: bytes of
    RAM the machine has for models; a plan for more would fail while it loads."""
    topology, memory = profile["layer_split"], profile.get("memory", {})
    asked = memory.get("backing", {}).get("experts", "auto")
    cards = offered_cards(topology.get("devices"), inventory, measured, reserves, unusable)
    speeds = speed_source(cards, topology.get("devices"))
    target = profile.get("speculative", {}).get("device", "auto")
    if demand.drafter:
        if target in (None, "auto"):
            demand = demand.with_drafter_last()
        else:                   # the stage keeps its limit in the profile; the drafter's share comes out of it
            owner = inventory.resolve(target)
            cards = [replace(card, reserved=card.reserved + demand.drafter) if inventory.resolve(card.device_uuid) is owner else card
                     for card in cards]
    # Without a limit nothing but the stages' own buffers goes to RAM: every expert has to fit in VRAM, as on one card.
    unlimited = "ram_limit_gib" not in memory and asked in ("auto", "device")
    ram = memory.get("ram_limit_gib", 0) if not unlimited else max(1, (available if available is not None else 1 << 50) // GIB)
    if not unlimited and available is not None and available // GIB < ram:
        speeds = "; ".join(filter(None, [f"{available / GIB:.1f} GiB of RAM is free, less than memory.ram_limit_gib ({ram}) allows", speeds]))
        ram = available // GIB
    fixed, head = topology.get("device_order") == "fixed", topology.get("head_ratios") or topology.get("head_rows")
    try:
        choice = split_layers(demand, cards, ram * GIB, "device" if unlimited else {"slots": "ram"}.get(asked, asked), fixed=fixed,
                              ratios=topology.get("layer_ratios"), head=head)
    except ValueError as error:
        if not unlimited or asked == "device":
            raise
        raise type(error)(f"{error}. With memory.ram_limit_gib (--ram-limit-gib) experts may stay in RAM") from None
    choice = replace(choice, speeds=speeds)
    stages = []
    needs = [stage_ram(stage, demand, choice.experts) for stage in choice.stages]
    if unlimited:
        ram = sum(needs)
        memory = {**memory, "ram_limit_gib": ram}
    needs = share_ram(needs, ram)
    for index, stage in enumerate(choice.stages):
        entry = {"backend": stage.card.backend, "device_uuid": stage.card.device_uuid, "stop_layer": stage.stop_layer,
                 "vram_limit_gib": stage.card.bytes // GIB}
        if choice.experts == "pools":
            entry["expert_ram_mib"] = pool_bytes(stage, demand, needs[index] * GIB) // MIB
        entry["ram_limit_gib"] = needs[index]
        stages.append(entry)
    explicit = {key: value for key, value in topology.items() if key not in ("devices", "device_order", "layer_ratios")}
    if topology.get("head_rows") is None and topology.get("head_ratios") is None:
        explicit["head_ratios"] = [0.0] * (len(stages) - 1) + [1.0]
    backing = {**memory.get("backing", {}), "experts": "device" if choice.experts == "device" else "ram"}
    return {**profile, "layer_split": {**explicit, "stages": stages}, "memory": {**memory, "backing": backing}}, choice


def stages_hold_experts(demand, profile, inventory, reserves=None):
    """Whether the stages a profile names hold all their experts in VRAM: ``(prompt chunk, "")``, the chunk 0 for the plan's own, or ``(None, why
    not)``. Every stage must fit its limit, and all stages of a card what is free there."""
    entries, head = profile["layer_split"]["stages"], profile["layer_split"].get("head_ratios") or profile["layer_split"].get("head_rows")
    head = None if type(head) is int else head          # the older way to cut the head between two stages
    target, drafter = profile.get("speculative", {}).get("device", "auto"), {}
    if demand.drafter:
        if target in (None, "auto"):
            demand = demand.with_drafter_last()
        else:
            drafter[inventory.resolve(target).key] = demand.drafter
    cards = [offered_cards([entry], inventory, reserves=reserves)[0] for entry in entries]
    keys = [inventory.resolve(entry["device_uuid"]).key for entry in entries]
    free = {key: offered_cards([{"device_uuid": key, "vram_limit_gib": sum(e["vram_limit_gib"] for e, k in zip(entries, keys) if k == key)}],
                               inventory, reserves=reserves)[0] for key in keys}
    why = ""
    for position, (chunk, resident) in enumerate(demand.resident or ((0, demand),)):
        used, short = dict(drafter), []
        for index, (card, key, first, stop) in enumerate(zip(cards, keys, [0, *(e["stop_layer"] for e in entries)], [e["stop_layer"] for e in entries])):
            need = beside_experts(resident, card.backend, first, stop, head_share(head, index, len(cards), first, stop, len(demand.fixed))) + sum(resident.experts[first:stop])
            used[key] = used.get(key, 0) + need
            missing = max(need - (card.bytes - card.reserved), used[key] - (free[key].bytes - free[key].reserved))
            if missing > 0:
                short.append(f"layers {first}-{stop - 1} need {missing / GIB:.1f} GiB more on {card.name or card.device_uuid}")
        if not short:
            return chunk if position else 0, ""
        why = "; ".join(short) + (f" (prompt chunks of {chunk})" if chunk else "")
    return None, why


def describe(choice):
    """One line per stage for the log, and why other expert placements were not used."""
    lines = [f"layers {s.first_layer}-{s.stop_layer - 1} on {s.card.name or s.card.device_uuid} "
             f"({s.card.bytes // GIB} GiB{f', {s.missing / GIB:.1f} GiB of experts outside VRAM' if s.missing else ''})"
             for s in choice.stages]
    names = {"device": "experts in VRAM", "ram": "experts copied in RAM", "pools": "experts in bounded RAM pools"}
    if choice.chunk:
        lines.append(f"prompt chunks of {choice.chunk} leave room for them")
    if choice.alone:
        lines.append(f"{choice.alone} could hold the whole model without a split")
    if choice.speeds:
        lines.append(choice.speeds)
    return "; ".join([names[choice.experts], *lines, *(f"not {names[k]}: {why}" for k, why in choice.rejected.items())])


def split_engines(profile, inventory):
    """The engines whose stages a split may use: those its profile names, or those of the machine's cards."""
    topology = profile["layer_split"]
    if topology.get("stages") not in (None, "auto"):
        return tuple(dict.fromkeys(entry["backend"] for entry in topology["stages"]))
    devices = ([inventory.resolve(entry["device_uuid"]) for entry in topology["devices"]] if topology.get("devices")
               else [device for device in inventory if device.kind == "discrete"])
    return tuple(dict.fromkeys(BACKENDS[device.vendor][0] for device in devices if device.vendor in BACKENDS))


__all__ = ["CardOffer", "LayerDemand", "SplitChoice", "StageNeeds", "automatic_split", "describe", "split_layers"]
