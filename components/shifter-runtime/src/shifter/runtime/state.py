"""Opaque sequence state, reservations, and exact prefix references."""

from __future__ import annotations

from array import array
from collections import OrderedDict
from dataclasses import dataclass, field
from hashlib import blake2b
from typing import Any

from .cleanup import add_note


def text_digest(tokens):
    """What identifies a committed text."""
    return blake2b(array("q", tokens).tobytes(), digest_size=16).digest()


@dataclass
class StateReservation:
    slot: int
    start: int
    count: int
    committed: bool = False


@dataclass(frozen=True)
class CheckpointRef:
    """``parts``: (key, bytes) of each piece of host memory it holds, where several checkpoints may hold the same piece. ``text``: the digest of the
    committed tokens whose state it is."""
    payload: Any
    position: int
    size_bytes: int
    parts: tuple = ()
    text: bytes | None = None

    @property
    def storage(self):
        return self.parts or ((id(self), self.size_bytes),)


@dataclass(frozen=True)
class PrefixIdentity:
    physical_model: str
    recipe_id: str
    logical_model: str
    mode: str
    state_format: str
    state_version: str = "1"
    numerical_provenance: str = ""
    input_identity: str = "text"
    preparation_scope: str = ""


class SequenceStatePool:
    """The lifetime of sequence state over a recipe-owned physical pool: leases, reservations, checkpoints. Every recipe gets its guarantees from here:

    * a lease that fails part way is given back, or its slot is `lost` and never used again;
    * a checkpoint is the state of exactly the committed text it is kept for, and only goes back behind that text;
    * all checkpoints of one pool, parked ones included, share its one allowance (`checkpoint_budget`)."""

    def __init__(self, resources):
        self.resources = resources
        self.lost = 0           # slots that a failed admission or release left in an unknown state

    @property
    def capacity(self):
        return int(getattr(self.resources, "capacity", 1))

    @property
    def supports_checkpoints(self):
        return all(callable(getattr(self.resources, name, None))
                   for name in ("snapshot", "restore"))

    def allocate(self, tokens=None):
        reserve_request = getattr(self.resources, "reserve_request", None)
        before = self._leased()
        try:
            slots = reserve_request(int(tokens)) if tokens is not None and callable(reserve_request) else self.resources.reserve(1)
        except BaseException as error:
            if (kept := self._leased() - before) > 0:       # nobody was told of these slots, so nobody can return them
                self.lost += kept
                add_note(error, f"{kept} sequence slot(s) stay taken")
            raise
        if not slots:
            return None
        return int(slots[0])

    def _leased(self):
        statistics = getattr(self.resources, "statistics", None)
        return int(statistics().get("leased", 0)) if callable(statistics) else 0

    @property
    def checkpoint_budget(self):
        """The bytes that all kept states of this pool may hold together; None: no such limit."""
        return getattr(self.resources, "checkpoint_byte_budget", None)

    def checkpoint_bytes(self, slot):
        """(bytes, bytes among them that no other kept state holds yet) of a checkpoint made now; None if the recipe does not say."""
        measure = getattr(self.resources, "checkpoint_bytes", None)
        return tuple(map(int, measure(int(slot)))) if callable(measure) else None

    def attach_media(self, slot, media):
        """Give a leased sequence the images of its prompt. The lease's end takes them away again."""
        attach = getattr(self.resources, "attach_media", None)
        if not callable(attach):
            raise NotImplementedError("loaded execution does not read images")
        attach(int(slot), media)

    def reserve(self, slot, start, count):
        if count < 1:
            raise ValueError("state reservation must contain work")
        frontier = self._frontier(slot)
        if frontier is not None and frontier != int(start):
            raise ValueError("state reservation does not continue the sequence frontier")
        return StateReservation(int(slot), int(start), int(count))

    @staticmethod
    def commit(reservation):
        reservation.committed = True

    def rollback(self, reservation):
        if reservation.committed:
            return
        truncate = getattr(self.resources, "truncate", None)
        if callable(truncate):
            truncate(reservation.slot, reservation.start)

    def checkpoint(self, slot, position, tokens=None):
        """The state behind the first ``position`` committed ``tokens``. Refused if the recipe's own record of the text is another one."""
        if not self.supports_checkpoints:
            raise NotImplementedError("loaded execution does not support state checkpoints")
        payload = self.resources.snapshot(int(slot))
        if payload is None:
            return None
        frontier = (int(payload[1]) if isinstance(payload, tuple) and len(payload) > 1
                    else int(getattr(payload, "position", position)))
        if frontier != position:
            raise RuntimeError("checkpoint frontier does not match committed position")
        raw = payload[0] if isinstance(payload, tuple) else payload
        size = (len(raw.encode()) if isinstance(raw, str) else len(raw)
                if isinstance(raw, (bytes, bytearray, memoryview)) else getattr(raw, "size_bytes", 0))
        text = None
        if tokens is not None:
            tokens = tuple(tokens[:position])
            if len(tokens) != position:
                raise RuntimeError("the state is ahead of the committed text")
            follows = getattr(raw, "follows", None)
            if callable(follows) and not follows(tokens):
                raise RuntimeError("the saved state does not follow the committed text of its request")
            text = text_digest(tokens)
        parts = getattr(raw, "storage", None)
        return CheckpointRef(payload, int(position), int(size), tuple(parts()) if callable(parts) else (), text)

    def restore(self, slot, checkpoint, tokens=None):
        """``tokens``: the text that the sequence goes on from. Its start has to be the checkpoint's."""
        if not self.supports_checkpoints:
            raise NotImplementedError("loaded execution does not support state checkpoints")
        if (tokens is not None and checkpoint.text is not None
                and text_digest(tuple(tokens[:checkpoint.position])) != checkpoint.text):
            raise RuntimeError("the kept state belongs to another text")
        payload = checkpoint.payload
        if isinstance(payload, tuple) and len(payload) == 3:
            self.resources.restore(int(slot), payload[0], int(payload[1]), int(payload[2]))
        else:
            self.resources.restore(int(slot), payload)
        if (frontier := self._frontier(slot)) is not None and frontier != checkpoint.position:
            raise RuntimeError(f"the restored state is at position {frontier}, not {checkpoint.position}")

    def _frontier(self, slot):
        frontiers = getattr(self.resources, "frontiers", None)
        if callable(frontiers):
            frontiers = frontiers()
        return None if frontiers is None else int(frontiers[slot])

    def fork(self, checkpoint):
        slot = self.allocate()
        if slot is None:
            return None
        try:
            self.restore(slot, checkpoint)
        except BaseException:
            self.release(slot)
            raise
        return slot

    def release(self, slot):
        """If this fails the slot is `lost`: what still runs in it is unknown, so nobody may use it again."""
        try:
            self.resources.release([int(slot)])
        except BaseException:
            self.lost += 1
            raise


@dataclass
class _PrefixBranch:
    edge: tuple[int, ...] = ()
    key: tuple | None = None
    children: dict[int, "_PrefixBranch"] = field(default_factory=dict)


_NOBODY = object()          # an owner without entries


class PrefixIndex:
    """Bounded longest-prefix index over recipe-owned opaque checkpoints.

    An identity says who can go on from a checkpoint. An ``owner`` says whose memory it takes: all identities of one owner share its limit of bytes.
    A piece of memory that several checkpoints hold counts once. ``held``: checkpoints the owner keeps outside the index (parked requests)."""

    def __init__(self, max_entries):
        if max_entries < 1:
            raise ValueError("prefix index capacity must be positive")
        self.max_entries = int(max_entries)
        self._entries = OrderedDict()
        self._roots = {}
        self._byte_bounded = set()
        self._periodic = set()
        self._owners = {}
        self.hits = 0
        self.reused_tokens = 0
        self.evictions = 0

    def lookup(self, identity, tokens):
        return self.match(identity, tokens)[0]

    def match(self, identity, tokens):
        """Return the usable checkpoint and any later divergence to checkpoint."""
        tokens = tuple(int(x) for x in tokens)
        node = self._roots.get(identity)
        best = None
        offset = 0
        while node and offset < len(tokens):
            if node.key is not None:
                best = node.key
            node = node.children.get(tokens[offset])
            if node is None:
                break
            part = tokens[offset:offset + len(node.edge)]
            if part != node.edge:
                for left, right in zip(part, node.edge):
                    if left != right:
                        break
                    offset += 1
                break
            offset += len(node.edge)
        if best is None:
            return None, offset if offset < len(tokens) else 0
        checkpoint = self._entries[best]
        self._entries.move_to_end(best)
        self.hits += 1
        self.reused_tokens += checkpoint.position
        return checkpoint, offset if checkpoint.position < offset < len(tokens) else 0

    def _insert(self, key):
        identity, tokens = key
        node = self._roots.setdefault(identity, _PrefixBranch())
        remaining = tokens
        while remaining:
            first = remaining[0]
            child = node.children.get(first)
            if child is None:
                node.children[first] = _PrefixBranch(remaining, key)
                return
            common = 0
            for left, right in zip(remaining, child.edge):
                if left != right:
                    break
                common += 1
            if common < len(child.edge):
                branch = _PrefixBranch(child.edge[:common])
                child.edge = child.edge[common:]
                branch.children[child.edge[0]] = child
                node.children[first] = branch
                child = branch
            node = child
            remaining = remaining[common:]
        node.key = key

    def _evict(self, key):
        identity, tokens = key
        node = self._roots[identity]
        path = []
        offset = 0
        while offset < len(tokens):
            child = node.children[tokens[offset]]
            path.append((node, tokens[offset], child))
            offset += len(child.edge)
            node = child
        node.key = None
        for parent, first, child in reversed(path):
            if child.key is not None:
                break
            if not child.children:
                del parent.children[first]
            elif len(child.children) == 1:
                rest = next(iter(child.children.values()))
                rest.edge = child.edge + rest.edge
                parent.children[first] = rest
        root = self._roots[identity]
        if root.key is None and not root.children:
            del self._roots[identity]
        del self._entries[key], self._owners[key]
        self._periodic.discard(key)
        self.evictions += 1

    def retained_bytes(self, owner=None, held=()):
        """What the checkpoints of ``owner`` (None: of everyone) and ``held`` take together."""
        parts = {}
        for key, entry in self._entries.items():
            if owner is None or self._owners[key] == owner:
                parts.update(entry.storage)
        for checkpoint in held:
            parts.update(checkpoint.storage)
        return sum(parts.values())

    def _bounded_victim(self, owner, latest):
        """What ``owner`` gives up first for ``latest``; None if it keeps nothing else."""
        keys = [key for key in self._entries if self._owners[key] == owner and key != latest]
        if not keys or keys[0][0] != latest[0]:
            return keys[0] if keys else None        # the least recently used of all is another input's
        keys = [key for key in keys if key[0] == latest[0]]
        chain = sorted((key for key in keys if latest[1][:len(key[1])] == key[1]), key=lambda x: len(x[1]))
        chain_set = set(chain)
        off_branch = [key for key in keys if key not in chain_set]
        if off_branch:
            leaves = [key for key in off_branch
                      if not any(len(other[1]) > len(key[1]) and other[1][:len(key[1])] == key[1]
                                 for other in keys)]
            if leaves:
                return leaves[0]
        # Remove densely spaced periodic points first. Savings from a retained point
        # grow with the gap to the preceding point and diminish with look-back distance.
        frontier = len(latest[1])
        candidates = []
        for index, key in enumerate(chain):
            if key not in self._periodic or (index == 0 and len(chain) > 1):
                continue
            position = len(key[1])
            previous = len(chain[index - 1][1]) if index else 0
            following = len(chain[index + 1][1]) if index + 1 < len(chain) else frontier
            candidates.append((min(position - previous, following - position) / (frontier - position), index, key))
        if candidates:
            return min(candidates)[2]
        return keys[0]

    def make_room(self, identity, tokens, measure, max_bytes, owner=None, held=()):
        """Before a checkpoint is copied: evict until it fits beside what ``owner`` keeps, so that the copy under way is within the limit too.
        ``measure()``: its (bytes, bytes that no kept one holds). False if it can never fit; then nothing is evicted."""
        key, owner = (identity, tuple(tokens)), identity if owner is None else owner
        if max_bytes is None:
            return True
        if measure()[0] + self.retained_bytes(_NOBODY, held) > max_bytes:
            return False
        while self.retained_bytes(owner, held) + measure()[1] > max_bytes:
            victim = self._bounded_victim(owner, key)
            if victim is None:
                return False
            self._evict(victim)
        return True

    def keep(self, identity, tokens):
        """Whether the state of this text is kept already; it then counts as just used."""
        key = (identity, tuple(tokens))
        if key not in self._entries:
            return False
        self._entries.move_to_end(key)
        self._periodic.discard(key)
        return True

    def discard(self, checkpoint):
        """Forget a checkpoint that could not be restored."""
        for key in [key for key, entry in self._entries.items() if entry is checkpoint]:
            self._evict(key)

    def publish(self, identity, tokens, checkpoint, max_bytes=None, periodic=False, owner=None, held=()):
        if max_bytes is not None and self.retained_bytes(_NOBODY, (*held, checkpoint)) > max_bytes:
            return
        owner = identity if owner is None else owner
        key = (identity, tuple(int(x) for x in tokens))
        if key not in self._entries:
            self._insert(key)
        self._entries[key], self._owners[key] = checkpoint, owner
        self._entries.move_to_end(key)
        if periodic:
            self._periodic.add(key)
        else:
            self._periodic.discard(key)
        if max_bytes is not None and checkpoint.size_bytes:
            self._byte_bounded.add(identity)
            while self.retained_bytes(owner, held) > max_bytes:
                self._evict(self._bounded_victim(owner, key) or key)
        unweighted = [candidate for candidate in self._entries if candidate[0] not in self._byte_bounded]
        for candidate in unweighted[:max(0, len(unweighted) - self.max_entries)]:
            self._evict(candidate)

    def clear(self):
        self._entries.clear()
        self._roots.clear()
        self._byte_bounded.clear()
        self._periodic.clear()
        self._owners.clear()

    def statistics(self):
        return {
            "entries": len(self._entries),
            "max_entries": self.max_entries,
            "retained_bytes": self.retained_bytes(),
            "hits": self.hits,
            "reused_tokens": self.reused_tokens,
            "evictions": self.evictions,
        }


__all__ = [
    "CheckpointRef", "PrefixIdentity", "PrefixIndex", "SequenceStatePool",
    "StateReservation",
]
