"""Opaque sequence state, reservations, and exact prefix references."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any


@dataclass
class StateReservation:
    slot: int
    start: int
    count: int
    committed: bool = False


@dataclass(frozen=True)
class CheckpointRef:
    payload: Any
    position: int
    size_bytes: int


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
    """Adapter over a recipe-owned physical sequence resource pool."""

    def __init__(self, resources):
        self.resources = resources

    @property
    def capacity(self):
        return int(getattr(self.resources, "capacity", 1))

    @property
    def supports_checkpoints(self):
        return all(callable(getattr(self.resources, name, None))
                   for name in ("snapshot", "restore"))

    def allocate(self, tokens=None):
        reserve_request = getattr(self.resources, "reserve_request", None)
        slots = reserve_request(int(tokens)) if tokens is not None and callable(reserve_request) else self.resources.reserve(1)
        if not slots:
            return None
        return int(slots[0])

    def reserve(self, slot, start, count):
        if count < 1:
            raise ValueError("state reservation must contain work")
        frontier = getattr(self.resources, "frontiers", None)
        if callable(frontier):
            frontier = frontier()
        if frontier is not None and int(frontier[slot]) != int(start):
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

    def checkpoint(self, slot, position):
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
        return CheckpointRef(payload, int(position), int(size))

    def restore(self, slot, checkpoint):
        if not self.supports_checkpoints:
            raise NotImplementedError("loaded execution does not support state checkpoints")
        payload = checkpoint.payload
        if isinstance(payload, tuple) and len(payload) == 3:
            self.resources.restore(int(slot), payload[0], int(payload[1]), int(payload[2]))
        else:
            self.resources.restore(int(slot), payload)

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
        self.resources.release([int(slot)])


@dataclass
class _PrefixBranch:
    edge: tuple[int, ...] = ()
    key: tuple | None = None
    children: dict[int, "_PrefixBranch"] = field(default_factory=dict)


class PrefixIndex:
    """Bounded longest-prefix index over recipe-owned opaque checkpoints."""

    def __init__(self, max_entries):
        if max_entries < 1:
            raise ValueError("prefix index capacity must be positive")
        self.max_entries = int(max_entries)
        self._entries = OrderedDict()
        self._roots = {}
        self._byte_bounded = set()
        self._periodic = set()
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
        del self._entries[key]
        self._periodic.discard(key)
        self.evictions += 1

    def _bounded_victim(self, identity, latest):
        keys = [key for key in self._entries if key[0] == identity and key != latest]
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
        return keys[0] if keys else latest

    def publish(self, identity, tokens, checkpoint, max_bytes=None, periodic=False):
        if max_bytes is not None and checkpoint.size_bytes > max_bytes:
            return
        key = (identity, tuple(int(x) for x in tokens))
        if key not in self._entries:
            self._insert(key)
        self._entries[key] = checkpoint
        self._entries.move_to_end(key)
        if periodic:
            self._periodic.add(key)
        else:
            self._periodic.discard(key)
        if max_bytes is not None and checkpoint.size_bytes:
            self._byte_bounded.add(identity)
            retained = sum(entry.size_bytes for k, entry in self._entries.items() if k[0] == identity)
            while retained > max_bytes:
                candidate = self._bounded_victim(identity, key)
                retained -= self._entries[candidate].size_bytes
                self._evict(candidate)
        unweighted = [candidate for candidate in self._entries if candidate[0] not in self._byte_bounded]
        for candidate in unweighted[:max(0, len(unweighted) - self.max_entries)]:
            self._evict(candidate)

    def clear(self):
        self._entries.clear()
        self._roots.clear()
        self._byte_bounded.clear()
        self._periodic.clear()

    def statistics(self):
        return {
            "entries": len(self._entries),
            "max_entries": self.max_entries,
            "retained_bytes": sum(item.size_bytes for item in self._entries.values()),
            "hits": self.hits,
            "reused_tokens": self.reused_tokens,
            "evictions": self.evictions,
        }


__all__ = [
    "CheckpointRef", "PrefixIdentity", "PrefixIndex", "SequenceStatePool",
    "StateReservation",
]
