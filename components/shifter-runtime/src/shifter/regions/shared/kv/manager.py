"""Shared residency for indexed sparse attention history.

The history of a sequence in a layer is a run of fixed-size blocks. Selection, masking and the index
belong to the recipe; this module only answers "where is block b on the GPU".

``device`` mode keeps every block on the GPU. ``ram`` mode keeps the complete committed history in
RAM and, on the GPU, a window of the newest blocks plus a cache of selected older blocks. Compute
writes new entries into the window; :meth:`commit` copies them to RAM and waits for the copy before
the GPU copy may be discarded, so cached and window blocks are dropped without writeback.

A cached block carries the ticket of its upload until that copy completes, so every reader waits for
the same copy. A window slot is leased while a selection reads it; an append that would wrap onto it
is refused with :class:`HistoryInUse`.

The cache grows and shrinks in chunks of blocks. Endpoints, host buffers and accounts are supplied
by the caller.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Geometry:
    layers: int
    block_tokens: int
    token_bytes: int         # key and value bytes of one token in one layer
    context_blocks: int      # history capacity of a sequence

    @property
    def block_bytes(self) -> int:
        return self.block_tokens * self.token_bytes


class HistoryInUse(RuntimeError):
    """A reader still holds this memory. Finish its selection, then try again."""


@dataclass
class Location:
    block: int
    buffer: object
    offset: int
    ticket: int = 0          # upload to wait for; 0 if the block was already there


@dataclass
class Selection:
    manager: "SparseKV"
    state: object                                     # the sequence being read
    locations: dict = field(default_factory=dict)     # block -> Location
    pinned: list = field(default_factory=list)        # cache keys held for the reader
    leased: list = field(default_factory=list)        # (layer, window slot) held for the reader
    open: bool = True

    def done(self):
        if self.open:
            self.manager._release(self)     # raises on a timeout; the selection stays held for a retry
            self.open = False


class _Sequence:
    """One sequence slot's storage. ``identity`` changes on every reset, so nothing cached for an
    earlier request can match a later one."""

    def __init__(self, layers):
        self.identity = None
        self.tokens = [0] * layers          # committed tokens
        self.history = None                 # RAM history (ram mode)
        self.window = [None] * layers       # device buffer per layer
        self.readers = 0
        self.leases: dict = {}              # (layer, window slot) -> [block, readers]


@dataclass
class _Cached:
    place: tuple             # (chunk, block index within it)
    ticket: int              # the upload that fills it; 0 once observed complete
    readers: int = 0


class SparseKV:
    def __init__(self, geometry: Geometry, *, endpoint, mode="ram", sequences=1, window_blocks=2,
                 cache_blocks=8, chunk_blocks=4, max_selected=4, host_buffer=None, device_account=None,
                 timeout=30.0):
        if mode not in ("device", "ram"):
            raise ValueError("sparse KV mode is 'device' or 'ram'")
        if mode == "ram" and (host_buffer is None or window_blocks < 1 or max_selected < 1
                              or chunk_blocks < 1 or cache_blocks < max_selected):
            raise ValueError("RAM mode needs host buffers, a window and a cache that holds one selection")
        self.geometry, self.endpoint, self.mode, self.timeout = geometry, endpoint, mode, timeout
        self.window_blocks = geometry.context_blocks if mode == "device" else min(window_blocks, geometry.context_blocks)
        self.max_selected, self.chunk_blocks = max_selected, chunk_blocks
        self._account = device_account
        self._chunks: list = []                        # cache buffers, chunk_blocks blocks each
        self._free: list = []                          # (chunk index, block index within it)
        self._cache: OrderedDict = OrderedDict()       # (identity, layer, block) -> _Cached
        self._abandoned: list = []                     # failed selections whose uploads are still running
        self._next_identity = 0
        self.statistics = dict.fromkeys(("window_hits", "cache_hits", "misses", "evictions",
                                         "uploaded_bytes", "committed_bytes"), 0)
        self.sequences = [_Sequence(geometry.layers) for _ in range(sequences)]
        try:
            for state in self.sequences:
                for layer in range(geometry.layers):
                    state.window[layer] = endpoint.alloc(self.window_blocks * geometry.block_bytes, device_account)
                if mode == "ram":
                    state.history = host_buffer(geometry.layers * geometry.context_blocks * geometry.block_bytes)
                    endpoint.register(state.history)
                self.reset_sequence(state)
            if mode == "ram":
                self.grow(cache_blocks)
        except BaseException:
            self.close()
            raise

    # --- sizes -------------------------------------------------------------
    @property
    def cache_capacity(self) -> int:
        return sum(chunk is not None for chunk in self._chunks) * self.chunk_blocks

    @property
    def cache_bytes(self) -> int:
        return self.cache_capacity * self.geometry.block_bytes

    def grow(self, blocks) -> int:
        """Allocate whole chunks until at least ``blocks`` more cache blocks exist."""
        added = 0
        while added < blocks:
            chunk = self.endpoint.alloc(self.chunk_blocks * self.geometry.block_bytes, self._account)
            index = next((i for i, existing in enumerate(self._chunks) if existing is None), len(self._chunks))
            if index == len(self._chunks):
                self._chunks.append(chunk)
            else:
                self._chunks[index] = chunk
            self._free.extend((index, i) for i in range(self.chunk_blocks))
            added += self.chunk_blocks
        return added

    def shrink(self, blocks) -> int:
        """Free whole chunks without readers, keeping one selection's worth. Returns blocks freed."""
        freed = 0
        for index in reversed(range(len(self._chunks))):
            if freed >= blocks or self.cache_capacity - self.chunk_blocks < self.max_selected:
                break
            if self._chunks[index] is None:
                continue
            held = [key for key, entry in self._cache.items() if entry.place[0] == index]
            if any(self._cache[key].readers for key in held):
                continue
            self._chunks[index].free()          # waits for uploads; if it raises, nothing has changed
            self._chunks[index] = None
            for key in held:
                del self._cache[key]
                self.statistics["evictions"] += 1
            self._free = [slot for slot in self._free if slot[0] != index]
            freed += self.chunk_blocks
        return freed

    # --- sequence lifecycle -------------------------------------------------
    def reset(self, slot):
        self._reap()
        state = self.sequences[slot]
        if state.readers:
            raise HistoryInUse(f"sequence slot {slot} still has readers")
        self.reset_sequence(state)

    def reset_sequence(self, state):
        for key in [key for key in self._cache if key[0] == state.identity]:
            self._free.append(self._cache.pop(key).place)
        self._next_identity += 1
        state.identity = self._next_identity
        state.tokens = [0] * self.geometry.layers

    # --- writing -----------------------------------------------------------
    def append_target(self, slot, layer, tokens):
        """Where the kernel writes the next ``tokens``: (buffer, byte offset). One block at a time.
        Raises HistoryInUse while a selection still reads the older block in that window slot."""
        buffer, offset, index = self._append_place(slot, layer, tokens)
        state = self.sequences[slot]
        lease = state.leases.get((layer, index))
        if lease is not None and lease[0] != state.tokens[layer] // self.geometry.block_tokens:
            self._reap()
            if (layer, index) in state.leases:
                raise HistoryInUse(f"block {lease[0]} of layer {layer} still has readers in the window")
        return buffer, offset

    def _append_place(self, slot, layer, tokens):
        g, state = self.geometry, self.sequences[slot]
        start = state.tokens[layer]
        if tokens < 1 or start % g.block_tokens + tokens > g.block_tokens:
            raise ValueError("an append stays inside one block")
        if start + tokens > g.context_blocks * g.block_tokens:
            raise ValueError("the context is full")
        index = start // g.block_tokens % self.window_blocks
        return state.window[layer], index * g.block_bytes + start % g.block_tokens * g.token_bytes, index

    def commit(self, slot, layer, tokens):
        """Publish appended tokens. In RAM mode they are in RAM when this returns."""
        g, state = self.geometry, self.sequences[slot]
        buffer, offset, _ = self._append_place(slot, layer, tokens)
        if self.mode == "ram":
            size = tokens * g.token_bytes
            host = self._history_offset(layer, 0) + state.tokens[layer] * g.token_bytes
            self.endpoint.wait(self.endpoint.download(buffer, offset, state.history, host, size), self.timeout)
            self.statistics["committed_bytes"] += size
        state.tokens[layer] += tokens

    def _history_offset(self, layer, block):
        return (layer * self.geometry.context_blocks + block) * self.geometry.block_bytes

    def blocks(self, slot, layer) -> int:
        """Blocks holding committed tokens, the last possibly partial."""
        return -(-self.sequences[slot].tokens[layer] // self.geometry.block_tokens)

    # --- reading -----------------------------------------------------------
    def select(self, slot, layer, blocks) -> Selection:
        """Device locations of the selected blocks, fetching the missing ones from RAM. Wait for each
        location's ticket before reading it, and call ``done()`` after the last read."""
        self._reap()
        g, state = self.geometry, self.sequences[slot]
        wanted = list(dict.fromkeys(int(b) for b in blocks))
        count = self.blocks(slot, layer)
        if any(b < 0 or b >= count for b in wanted):
            raise ValueError("selection outside the committed history")
        # The block being appended owns a window slot already, so it displaces the oldest one.
        writing = state.tokens[layer] // g.block_tokens
        in_window = [b for b in wanted if self.mode == "device" or writing - b < self.window_blocks]
        older = [b for b in wanted if b not in in_window]
        if len(older) > self.max_selected:
            raise ValueError(f"a selection has at most {self.max_selected} blocks outside the window")
        selection = Selection(self, state)
        state.readers += 1
        for block in in_window:
            index = block if self.mode == "device" else block % self.window_blocks
            selection.locations[block] = Location(block, state.window[layer], index * g.block_bytes)
            state.leases.setdefault((layer, index), [block, 0])[1] += 1
            selection.leased.append((layer, index))
        self.statistics["window_hits"] += len(in_window)
        try:
            for block in older:
                selection.locations[block] = self._fetch(state, layer, block, selection)
        except BaseException:
            try:
                selection.done()
            except Exception:                       # its uploads may still run: keep it held and retry later
                self._abandoned.append(selection)
            raise
        return selection

    def _reap(self):
        """Release failed selections whose uploads have completed since."""
        self._abandoned = [s for s in self._abandoned if not self._release_if_done(s)]

    def _release_if_done(self, selection) -> bool:
        if not all(self.endpoint.done(location.ticket) for location in selection.locations.values()):
            return False
        selection.done()
        return True

    def _fetch(self, state, layer, block, selection):
        g = self.geometry
        key = (state.identity, layer, block)
        entry = self._cache.get(key)
        if entry is not None:
            self.statistics["cache_hits"] += 1
        else:
            if not self._free:
                victim = next((k for k, value in self._cache.items() if not value.readers), None)
                if victim is None:
                    raise HistoryInUse("every cached block has a reader")
                self._free.append(self._cache.pop(victim).place)
                self.statistics["evictions"] += 1
            chunk, index = place = self._free[-1]
            ticket = self.endpoint.upload(state.history, self._history_offset(layer, block),
                                          self._chunks[chunk], index * g.block_bytes, g.block_bytes)
            self._free.pop()
            entry = self._cache[key] = _Cached(place, ticket)
            self.statistics["misses"] += 1
            self.statistics["uploaded_bytes"] += g.block_bytes
        self._cache.move_to_end(key)
        entry.readers += 1
        selection.pinned.append(key)
        chunk, index = entry.place
        location = selection.locations[block] = Location(block, self._chunks[chunk], index * g.block_bytes, entry.ticket)
        if entry.ticket and self.endpoint.done(entry.ticket):
            entry.ticket = location.ticket = 0
        self.endpoint.check_usable()                                # its outstanding uploads may never land
        return location

    def _release(self, selection):
        uploads = [location.ticket for location in selection.locations.values() if location.ticket]
        if uploads:
            self.endpoint.wait(max(uploads), self.timeout)
        for key in selection.pinned:
            self._cache[key].readers -= 1
        for key in selection.leased:
            lease = selection.state.leases[key]
            lease[1] -= 1
            if not lease[1]:
                del selection.state.leases[key]
        selection.state.readers -= 1

    def close(self):
        if self.endpoint is None:
            return
        self.endpoint.drain()
        for state in self.sequences:            # each entry is forgotten only after it is really free
            for layer, buffer in enumerate(state.window):
                if buffer is not None:
                    buffer.free()
                    state.window[layer] = None
            if state.history is not None:
                state.history.close()
                state.history = None
        while self._chunks:
            if self._chunks[-1] is not None:
                self._chunks[-1].free()
            self._chunks.pop()
        self._free, self.endpoint = [], None
        self._cache.clear()
        self._abandoned.clear()
