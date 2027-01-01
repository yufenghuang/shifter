"""The native SYCL prefill of a prompt, beside the engine's general one."""
import os
from pathlib import Path

import numpy as np

from shifter.recipes.shifter.qwen4_moe.prompt_features import requested
from shifter.recipes.shifter.qwen4_moe.sycl_checkpoint import bf16, planes

from shifter.installation.gpu_probes import LEVEL_ZERO_ENV
from shifter.recipes.types.native_runtime import DRIVER_BYTES


def tap_ring(program, slot):
    """The ring of this sequence's feature rows (device rows), or None."""
    return program._tap_ring if program._tap_ring is not None and slot == program._tap_slot else program._tap_rings.get(slot)


def owned_layers(program):
    """The layers this card runs: the model's, or a stage's range."""
    return range(program._host_stage_first or 0, program.stage_stop or len(program.config["layer_types"]))


def begin_restore(program, n, slot=0):
    if (owned_layers(program) != range(len(program.config["layer_types"])) or program.positions[slot] or
            (requested(program, slot).layers and tap_ring(program, slot) is None) or not 32 <= n < program.capacity):
        raise ValueError("SYCL import requires a fresh slot and room to decode")
    program.changes += 1
    program._failed = True


def _history(read, name):
    # engine histories use FP32 while the SYCL convolutions keep BF16.
    return (read(name, "<u2").astype("<u4") << 16).tobytes()


def restore_layer(program, layer, n, read, timings=None, widened=False):
    """Import one layer's state (its planes are all that `read` has to know about)."""
    from time import perf_counter as clock
    spent = timings if timings is not None else {}

    def charge(part, since):
        spent[part] = spent.get(part, 0.0) + clock() - since
    weights = program.weights
    load = weights.device._import_prefill
    if program.config["layer_types"][layer] == "linear_attention":
        t = clock()
        state, _ = program._gdn_entry(layer)
        recurrence, conv = read(f"{layer}.rec", "<u1").tobytes(), _history(read, f"{layer}.conv")
        charge("gdn_prepare", t)
        t = clock()
        load(state, None, None, None, n, recurrence, conv)
        charge("gdn_load", t)
    else:
        t = clock()
        state, index = program._attention_state(layer, 0)
        if index is not None and widened:
            projected = read(f"{layer}.qsaf", "<f4").reshape(n,640)
            for start in range(0,n,8192):
                index.advance_device(projected[start:start+8192].ravel())
        elif index is not None:
            projected = read(f"{layer}.qsa", "<u2").reshape(n,640)
            for start in range(0,n,8192):
                batch = projected[start:start+8192].astype("<u4") << 16
                index.advance_device(batch.view("<f4").ravel())
        charge("qsa", t)
        t = clock()
        rows = n * program.config["num_key_value_heads"]
        cache = np.empty((rows, 516), np.uint8)
        for name, begin, end in (("k",0,256), ("v",256,512), ("ks",512,514), ("vs",514,516)):
            cache[:,begin:end] = read(f"{layer}.{name}", np.uint8).reshape(rows,end-begin)
        packed = cache.tobytes()
        charge("kv_pack", t)
        t = clock()
        load(None, None, state, None, n, packed, b"")
        charge("kv_load", t)
    restore_routes(program, layer, n, read, spent)


def restore_routes(program, layer, n, read, spent):
    from time import perf_counter as clock
    weights = program.weights
    if layer in weights.cpu_expert_layers:
        t = clock()
        bank = weights._operand(f"model.language_model.layers.{layer}.mlp.experts.gate_up_proj",
                                expert=0, part=0)
        routes = read(f"{layer}.ids", "<u4")
        if len(routes) != min(n,512)*8 or np.any(routes >= 256):
            raise ValueError("invalid SYCL route history")
        weights.device._import_prefill(None, None, None, bank, n, routes.tobytes(), b"")
        spent["routes"] = spent.get("routes", 0.0) + clock() - t


def adopt_layer(program, layer, n, read, timings=None, windowed=None, slot=0):
    """The SYCL prefill has written one layer's state straight into the engine buffers (InProcessPrefill._bind_states): bring the
    receiving objects up to date (the index update over the staged rows, the positions).
    `windowed` (D74), for a prompt that ran window by window: (stage row, rows, last window). Each window's layer leaves its index rows
    at that row of the stage and its KV rows behind the earlier ones; the recurrent state, the positions and the routes are the last
    window's."""
    from time import perf_counter as clock
    spent = timings if timings is not None else {}
    last = windowed is None or windowed[2]
    t = clock()
    if program.config["layer_types"][layer] == "linear_attention":
        if not last:
            return
        state, _ = program._gdn_entry(layer)
        state._adopt_prefill(n, slot)
        spent["gdn_adopt"] = spent.get("gdn_adopt", 0.0) + clock() - t
    else:
        state, index = program._attention_state(layer, slot)
        if index is not None:
            if windowed is None:
                for start in range(0, n, 8192):
                    index._advance_staged(start, min(8192, n - start))
            else:
                index._advance_staged(windowed[0], windowed[1])
        spent["qsa"] = spent.get("qsa", 0.0) + clock() - t
        if last:
            state._adopt_prefill(n)
    if last:
        restore_routes(program, layer, n, read, spent)


def finish_restore(program, ids, read, timings=None, slot=0, features=None, in_place=False):
    """Import what is not per layer (the PLE history, the requested features) and make the slot ready to decode. `in_place`: the
    session wrote the feature rows into the sequence's ring itself."""
    from time import perf_counter as clock
    spent = timings if timings is not None else {}
    n = len(ids)
    weights = program.weights
    t = clock()
    weights.device._import_prefill(None, program._ple_state(), None, None, n, _history(read, "ple"), b"", slot)
    spent["ple"] = spent.get("ple", 0.0) + clock() - t
    keep = weights.host_inputs.order - 1
    program._history[slot] = tuple(map(int, ids[n-keep:]))
    program.changes += 1
    program.positions[slot] = n
    features = requested(program, slot) if features is None else features
    if features.layers and not in_place:
        count = min(n, program.TAP_POSITIONS)
        positions = np.arange(n-count,n) % program.TAP_POSITIONS
        for i, layer in enumerate(features.layers):
            rows = read(f"{layer}.features", "<u2").reshape(count,2048)
            ring = np.zeros((program.TAP_POSITIONS,2048), "<u2")
            ring[positions] = rows
            weights.device.write_bytes(tap_ring(program, slot), i*ring.nbytes, ring.view("<f4").ravel())
    features.finish(ids, 0, read)
    program._failed = False


# Flags of the measured native SQ3 prefill; the SYCL forward reads them when it starts.
SYCL_PREFILL_ENV = {"SHIFTER_B70_LANES_ONLY": "1", "SHIFTER_B70_NO_INT8_EXPAND": "1", "SHIFTER_B70_NO_PLANAR": "1",
                    "SHIFTER_B70_SQ3_PREFILL": "1", "SHIFTER_B70_HOST_EMBEDDING": "1"}
UNPLACED = (1 << 64) - 1

# What the session needs to stay inside its grant at the speed of a larger one (D51, measured at 8,192 tokens): the Level Zero
# driver otherwise keeps freed device allocations in a cache of its own (about 3 GB on a 32 GB card) that no grant can see; the dense
# A8 layouts are built per layer; two expert banks and one epoch of host run-ahead cost nothing measurable.
SESSION_ENV = {**LEVEL_ZERO_ENV,
               "SHIFTER_B70_BANKS": "2", "SHIFTER_B70_EPOCHS": "1"}


def configure_runtime():
    """Set the SYCL runtime's environment. Before the process makes its first SYCL call: the driver reads its keys once."""
    for key, value in {**SYCL_PREFILL_ENV, **SESSION_ENV}.items():
        os.environ.setdefault(key, value)
    os.environ.setdefault("ONEAPI_DEVICE_SELECTOR", "level_zero:gpu")


def device_bytes_held():
    """Device memory this process holds, from the kernel's per-client accounting: every DRM client's own bytes plus the bytes
    clients share, counted once. It sees what no allocator ledger does (driver and runtime memory)."""
    own, shared = 0, 0
    clients = set()
    try:
        names = os.listdir("/proc/self/fdinfo")
    except OSError:
        return 0
    for name in names:
        try:
            text = Path(f"/proc/self/fdinfo/{name}").read_text()
        except OSError:
            continue
        info = dict(line.split(":", 1) for line in text.splitlines() if ":" in line)
        client = info.get("drm-client-id", "").strip()
        if not client or client in clients:
            continue
        clients.add(client)
        values = {}
        for key in ("drm-total-vram0", "drm-shared-vram0"):
            number = info.get(key, "").split()
            unit = {"KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30}.get(number[1] if len(number) > 1 else "", 1)
            values[key] = int(number[0]) * unit if number and number[0].isdigit() else 0
        own += values["drm-total-vram0"] - values["drm-shared-vram0"]
        shared = max(shared, values["drm-shared-vram0"])
    return own + shared


SESSION_BYTES = 5 << 30         # what the session holds at most when nothing limits it (measured with 8,192 tokens: 4.7 GB)


def engine_bytes(program):
    """What the engine takes of its card once every sequence state is full, with 1 GiB for decoding scratch, snapshots and feature rows."""
    return program.weights.device.statistics()["device_bytes"] + program.slots * program.slot_bytes(program.capacity) + (1 << 30)


def stage_session_off(program, budget):
    """Why a layer range with every expert on the card has no room for the session under this device budget (0: the whole card), or ""."""
    needed = engine_bytes(program) + SESSION_BYTES
    if not budget or needed <= budget:
        return ""
    return f"the VRAM limit is too small for it (this layer range needs {-(-(needed + DRIVER_BYTES['sycl']) >> 30)} GiB)"


def session_off(budget, context):
    """Why a model with this device budget (0: the whole card) and context keeps no memory for the native session (D63, D65), or ""."""
    # D63: the fixed share is sized for 16 GiB (fixed_need): as the cap shrinks, more experts miss, the rotating banks grow past the
    # share, and the copies spill to the SSD. Measured at 8,192 tokens / 8 GiB RAM: 12 GiB native 1,043 tok/s against 2,253-2,842
    # for the mirrored general prefill; 16 GiB 9,041 against 4,525; 20 GiB 9,774. The session is used from this budget up. A
    # 16 GiB card share that also holds a vision encoder is below it: there the session declined every prompt and only cost cache.
    # D65: its share comes out of the decode cache (at 16 GiB 2.4 GB fewer resident experts: 1,024-token prompts then run at
    # 1,390 tok/s instead of 2,160). A deployment whose context is too short for the session to win keeps the cache; with no cap
    # (a full card) nothing is taken from anything.
    least = int(os.environ.get("SHIFTER_SYCL_MIN_BUDGET_MIB", "15360")) << 20
    longest = int(os.environ.get("SHIFTER_SYCL_RESERVE_CONTEXT", "6144"))
    if 0 < budget < least:
        return f"the VRAM limit is too small for it (set at least {-(-(least + DRIVER_BYTES['sycl']) >> 30)} GiB beside what a vision encoder takes, or no limit)"
    if budget and context <= longest:
        return f"under a VRAM limit, a context of {context} tokens is too short for it (set more than {longest}, or no VRAM limit)"
    return ""


def largest_layer(weights):
    """Bytes of the experts of the layer that has the most, among the layers whose experts may be in RAM."""
    return max((sum(weights._extents[tensor][1] for tensor in planes) for planes in weights._expert_banks), default=0)


class InProcessPrefill:
    """D50: the native SYCL prefill in this process, reading the engine store's weights.

    It reads dense tensors and resident expert slots in place; RAM-tier experts are copied from the store's blocks one layer ahead.
    """

    _media = None               # the PromptMedia the session was told of last
    ledger = _charged = None    # of a full card: what the session holds is charged there, beside the engine's own memory

    def __init__(self, program, module, inventory, device_uuid):
        configure_runtime()
        weights = program.weights
        self.program = program
        self.session = module.Session(str(weights.path), str(inventory), device_uuid, 1 << 40)
        tensors = [(offset, nbytes, slab, at) for (offset, nbytes), (slab, at, _) in
                   zip(weights._extents, weights.device.bindings(), strict=True) if slab != UNPLACED]
        self.session.set_dense(weights.device.slab_memory(), tensors)
        # D67: on the full card of the SYCL engine the experts live once, in the lane layout of the GEMM below: the store converts every
        # layer in place (a few ms per layer, once), decode runs the lane twins of its kernels over the same bytes and this session
        # reads them directly: no per-prompt repack (75 ms of a 7,691-token prompt), no second copy.
        self.lane_store = bool(getattr(weights, "lane_store", False)) and weights.convert_lane_layers()
        self.session.set_lane_store(self.lane_store)
        self._registered = False
        self.last = {}
        self.layers = owned_layers(program)
        self.session.set_layers(self.layers.start, self.layers.stop)
        self.direct = os.environ.get("SHIFTER_SYCL_DIRECT_STATE", "1") != "0"
        # D50: the session owns only scratch for the length of a prompt. After each prompt it gives its cached scratch blocks, expert
        # banks and dense A8 layouts (about 4.7 GB at 8,192 tokens) back to the driver, which costs 1-8 ms and about 2% of the next
        # prompt (they are allocated and built again). SHIFTER_SYCL_KEEP_MEMORY=1 keeps them for an owner that has the room.
        # D52: the session's buffers are allocated once and overwritten by every prompt (freeing and allocating them again costs
        # ~0.6 s per 8,192-token prompt: the driver clears new device memory). They are charged to the device budget for good:
        # the decode cache is sized around them. SHIFTER_SYCL_KEEP_MEMORY=0 gives them back after each prompt.
        self.keep_memory = os.environ.get("SHIFTER_SYCL_KEEP_MEMORY", "1") == "1"
        self._bound = {}
        # The store's budget is the device's: the session may hold what is left of it once the store has what it holds, and the
        # general scratch the in-process prefill makes idle is given back first (the shared prefill grant). The arena is the
        # stream-ordered scratch inside the grant.
        # D52: nothing here is sized for one card. The cap is the planner's device budget (whatever --vram-gib or the card gives);
        # the session's need is estimated per prompt length and corrected by what prompts of that length really held; the engine
        # state the prompt adds while it runs (attention caches) is learned the same way.
        self.cap = int(weights.device_budget)
        # D66: with no cap (a full card: every expert and dense tensor resident, nothing to spill) the session is not held to a share.
        # It keeps the matrix units' layouts of the dense tensors between prompts (25 ms of a 7,691-token prompt otherwise) and runs
        # the prompt in one window (the bridge's shape: 8% faster than windows of 4,096 tokens, whose only purpose is a smaller arena).
        # Under a cap the layouts are built per layer and given back, and the windows stay at 4,096. SHIFTER_SYCL_KEEP_DENSE=1/0
        # forces either.
        # A limit that holds every expert spills nothing either: the session then has what the store leaves of it (roomy, see _grant).
        self.full_card = self.cap == 0 or not weights.expert_bytes and self._room() > 0
        keep = os.environ.get("SHIFTER_SYCL_KEEP_DENSE")
        if not (self.full_card if keep is None else keep == "1"):
            os.environ.setdefault("SHIFTER_B70_JIT_DENSE_RELEASE", "1")
        self.margin = int(os.environ.get("SHIFTER_SYCL_MARGIN_MIB", "32")) << 20
        self.arena = int(os.environ.get("SHIFTER_SYCL_ARENA_MIB", "-1"))
        self.arena = self.arena << 20 if self.arena >= 0 else None     # None: sized from the grant
        self.enforce = os.environ.get("SHIFTER_SYCL_GRANT", "1") != "0"
        # D58: on the SYCL engine one runtime owns the device memory: the session gets a fixed share,
        # reserved when the decode cache is sized (external_prefill_bytes), instead of a grant measured before every prompt. The
        # measured grant drifted below the learned need once decode had grown its state, and its fallback (the general prefill
        # next to the session's buffers) broke the cap. Exceeding the share is an error, not a fallback.
        self.fixed_share = True
        # banks, lane layouts, tables, small copies. Within a fixed share the session trims its block cache to fit (peak 2,524 MiB
        # in a 2,528 MiB share at 8,192 tokens); reserving its unconstrained peak (2,112 here) shrank the decode cache and cost
        # 20% of the prefill (D58).
        # Three of its buffers hold the experts that one layer lacks, at worst the whole layer. 1,792 MiB covers layers of up to 417 MiB
        # (SQ3_K_XL); a larger format adds the difference, or its prompts run out of the share (SQ4_K_XL at 20 GiB: 480 MiB in a layer).
        self.fixed_need = (int(os.environ.get("SHIFTER_SYCL_FIXED_MIB", "1792")) << 20) + 3 * max(0, largest_layer(weights) - (417 << 20))
        self.token_need = int(os.environ.get("SHIFTER_SYCL_TOKEN_KIB", "176")) << 10      # per-token activations of a slice (arena)
        # Each layer runs its tokens in slices of this many: one fetch of the layer's weights, activations of one slice (4,096 keeps
        # the 8,192-token result bit-identical; measured arena peak 681 MiB against 1,146 unsliced, 4% slower).
        self.slice = int(os.environ.get("SHIFTER_SYCL_SLICE", "0" if self.full_card else "4096"))
        # Shorter prompts take the general prefill: this path copies every expert the device lacks (a fixed ~0.8 s at 16 GB),
        # the engine one only the routed misses. Measured at 16 GB: 1,024 / 2,048 / 4,096 / 8,192 tokens give 1,302 / 2,533 /
        # 4,938 / 8,782 tok/s here against 2,108 / 3,784 / 5,636 / 5,579 for engine (crossover ~5,000; lower at 20 GB).
        # D65: the session is worth its fixed cost where it copies little. It copies every expert the device lacks, at the link's rate,
        # however short the prompt; the general prefill copies the routed ones only and runs at `general_rate`. From `min_tokens` up the
        # session is used when its copies take no more than `copy_share` of the time the general prefill would. Fully resident (32 GB)
        # that is every prompt from 1,024 tokens (4,187 tok/s against 4,250 at 1,024, 1.24x at 2,048, 1.6x from 4,096); at 16 GiB the
        # crossover is ~5,300 tokens (measured ~5,000).
        # D74: with every expert resident (a full card) the session copies nothing, and from 32 tokens (the smallest import) it beats the program's
        # prefill kernels by 3-4x (32 / 64 / 128 / 256 / 512 tokens: 45 / 45 / 44 / 51 / 65 ms against 145 / 230 / 384 / 143 / 195 ms).
        self.min_tokens = int(os.environ.get("SHIFTER_SYCL_MIN_TOKENS", "32" if self.full_card else "1024"))
        self.link = float(os.environ.get("SHIFTER_SYCL_LINK_GBPS", "10.0")) * 1e9
        self.general_rate = float(os.environ.get("SHIFTER_SYCL_GENERAL_RATE", "5600"))
        self.copy_share = float(os.environ.get("SHIFTER_SYCL_COPY_SHARE", "0.8"))
        self._described = None
        self.session.set_slice(self.slice)
        self.general_growth = int(os.environ.get("SHIFTER_SYCL_GENERAL_TOKEN_KIB", "84")) << 10
        self.ledger = getattr(weights, "device_ledger", None) if self.full_card else None
        # Elastic: the session gives everything back between prompts (`step_aside`), and the general prefill then takes the same bytes.
        weights.device.declare_region(self.REGION, elastic=True, release=lambda size: self.step_aside())
        self.learned = {}      # prompt tokens -> (bytes outside the arena, arena bytes in use) at the session's peak
        self.arena_slack = 64 << 20
        self.max_tokens = int(os.environ.get("SHIFTER_SYCL_MAX_TOKENS", "8192"))
        # The decode cache is sized once, after the first prefill: it leaves the session room for the next prompt, as it leaves
        # the general prefill room for its scratch.
        # The engine state the prompt adds while the session runs (attention caches) is part of the general scratch peak, so it is
        # reserved with the session.
        # What the session keeps between prompts (the SYCL runtime, small resident copies) is reserved too.
        self.residual = int(os.environ.get("SHIFTER_SYCL_RESIDUAL_MIB", "320")) << 20   # the SYCL runtime itself
        weights.prefill_rows_bytes = program.prefill_rows_bytes
        weights.external_prefill_bytes = self.need(self.max_tokens) + self.general_growth * self.max_tokens + self.margin + self.residual

    SESSION_BYTES = SESSION_BYTES

    def _room(self):
        """Bytes of the device limit that are left for the session, when they are enough to run it as on a card without a limit; else 0."""
        room = self.cap - engine_bytes(self.program)
        return room if room >= self.SESSION_BYTES else 0

    def window(self, n):
        """The window size of an n-token prompt: 0 for one window, None when this session cannot take the prompt. A longer prompt runs
        window by window (D74: windows of at most `max_tokens`, multiples of 128; the last holds at least the 512 positions whose routes
        the importer reads) and needs the whole card and the direct state sinks: the session keeps the prompt's KV rows in its own layout
        until the end."""
        if n <= self.max_tokens:
            return 0
        if not (self.full_card and self.direct) or os.environ.get("SHIFTER_SYCL_WINDOWS", "1") == "0":
            return None
        size = self.max_tokens // 128 * 128
        least = size // 2
        while size >= least:
            if n - (-(-n // size) - 1) * size >= 512:
                return size
            size -= 128
        return None

    LEAST_WINDOW = 2048

    def narrow(self):
        """Halve the windows of a prompt: the card has no room for the scratch of the present ones beside this model and context. False
        when they are as small as they get. The session gives back what it holds, and its arena is made again for the smaller windows."""
        if not self.full_card or self.max_tokens // 2 < self.LEAST_WINDOW:
            return False
        self.max_tokens //= 2
        self.learned.clear()
        self.session.trim()
        self._peak = 0
        self._settle()
        return True

    def _learned(self, n):
        known = [v for t, v in self.learned.items() if t >= n]
        return (max(v[0] for v in known), max(v[1] for v in known)) if known else None

    def need(self, n):
        """Device bytes the session needs for an n-token prompt (beyond the runtime it already holds): the default estimate until a
        prompt at least this long has run, then what it used (blocks outside the arena + the arena's in-use peak + slack)."""
        learned = self._learned(n)
        if learned is None:
            return self.fixed_need + self.token_need * (min(n, self.slice) if self.slice else n)
        return learned[0] + learned[1] + self.arena_slack

    def _arena_bytes(self, n, grant):
        if self.arena is not None:
            return self.arena
        learned = self._learned(n)
        arena = learned[1] + self.arena_slack if learned else self.token_need * (min(n, self.slice) if self.slice else n)
        if self.full_card:
            # No cap: the arena is made once, by the first prompt, and kept: size it for the largest window, or a longer prompt after a
            # short one finds it too small and every block it cannot serve comes from the driver (20-50 ms, 100-150 us a block).
            arena = max(arena, self.token_need * (min(self.max_tokens, self.slice) if self.slice else self.max_tokens))
        return min(arena, grant)

    ENGINE_MARGIN = 64 << 20    # of a full card, for what the engine allocates while a prompt runs in the session
    REGION = "native prefill"   # the session allocates by itself: what it is lent and what it keeps is charged here
    _peak = 0                   # the most the session has held of the card
    _lent = False               # a prompt runs in the session: from `_charge` to `_settle` it cannot give anything back

    def _charge(self):
        """Lend the session what the card's ledger has left, for one prompt. Returns the bytes. `_settle` ends the loan."""
        self._uncharge()
        room = self._free()
        if room < (self._peak or self.SESSION_BYTES) + self.ENGINE_MARGIN:
            # Decode steps ran since the last prompt, or between two chunks of this one: what they left idle is this prompt's room.
            self.program.release_prefill_rows()
            self.program.weights.device.trim_scratch()
            room = self._free()
        share = max(min(room, self._peak), room - self.ENGINE_MARGIN)
        self._charged = self.program.weights.device.charge_region(self.REGION, share)
        self._lent = True
        return share

    def _free(self):
        """What the session may take now: what the card has left, less what other regions of it are still owed."""
        return self.program.weights.device.region_room(self.REGION)

    def _uncharge(self):
        if self._charged is not None:
            self._charged.free()
            self._charged = None

    def step_aside(self):
        """Give the card back: for the general prefill, which needs its own scratch, or for a decode step that is short of memory (the region's
        release). The next prompt takes what is free then. Not while a prompt runs in the session: its memory is in use."""
        if self._lent:
            return
        chunks = self.program.stage_prefill or self.program.chunk_prefill
        if chunks is not None and chunks.held is not None:
            chunks.leave((chunks.held,))    # the state of a prompt between two of its chunks; the next one reads it from the engine again
        self.session.trim()
        self._uncharge()

    def _settle(self, held=None):
        """After a prompt the ledger keeps what the session held at its peak for the next one. Until then it is a cache that gives way."""
        self._lent = False
        if self.ledger is not None:
            self._peak = max(self._peak, held["gpu_peak"] if held is not None else 0)
            self._uncharge()
            self._charged = self.program.weights.device.charge_region(self.REGION, min(self._peak, self._free()))

    def _grant(self, n):
        """The part of the device budget nothing else holds or will take while the prompt runs; None if the session does not fit
        (the caller prefills through engine)."""
        if self.fixed_share:
            share = self.fixed_need + self.token_need * (min(self.max_tokens, self.slice) if self.slice else self.max_tokens) + self.margin
            # D66: with no cap (a full card) the session's buffers are not held to the share
            # (a limit it fits under in full is checked by _room, once)
            if self.ledger is not None:
                share = self._charge()
                self.session.set_budget(share, self._arena_bytes(n, share), keep=True)
            else:
                self.session.set_budget(0 if self.full_card else share, self._arena_bytes(n, share))
            return share
        if not self.enforce:
            self.session.set_budget(0, self.arena or 0)
            return 0
        held = self.session.memory(False, False)
        tracked = held["device"] + held["shared"]
        others = device_bytes_held() - tracked     # the store, and the runtime's own memory (a scan of every DRM client: about 1 ms)
        grant = self.cap - others - self.general_growth * n - self.margin
        if os.environ.get("SHIFTER_SYCL_GRANT_LOG"):
            stats = self.program.weights.device.statistics()
            mib = lambda b: int(b) >> 20
            print("grant-log", {"grant": mib(grant), "others": mib(others), "session": mib(tracked),
                                **{k: mib(v) for k, v in stats.items() if k.endswith("bytes") and isinstance(v, int) and v > (64 << 20)}}, flush=True)
        self._last_grant = (grant, self.need(n), others, self.general_growth * n)
        if grant < self.need(n):
            return None
        self.session.set_budget(grant, self._arena_bytes(n, grant))
        return grant

    def lend(self, n):
        """The same for a caller that has no other way to run the prompt: it never starts without the memory."""
        grant = self._grant(n)
        if grant is None:
            have, need, *_ = self._last_grant
            raise MemoryError(f"the native prefill needs {need >> 20} MiB of the GPU memory budget and {max(0, have) >> 20} MiB are free")
        return grant

    def _residency(self):
        """(bytes of experts the device lacks, fingerprint of the placement) from the store, without describing anything."""
        weights = self.program.weights
        experts = weights.reader.config["num_experts"]
        banks = [list(planes) for planes in weights._expert_banks]
        missing, fingerprint = weights.device.residency_summary(banks)
        per_expert = [sum(weights._extents[tensor][1] // experts for tensor in planes) for planes in banks]
        return sum(count * size for count, size in zip(missing, per_expert, strict=True)), fingerprint

    def worth(self, n, missed):
        """Whether an n-token prompt that leaves `missed` bytes of experts off the device runs faster through the session."""
        return n >= self.min_tokens and missed / self.link <= self.copy_share * n / self.general_rate

    def _describe_experts(self, fingerprint=None):
        if fingerprint is not None and fingerprint == self._described:
            return          # the session still holds the descriptions of this exact placement
        self._describe_all()
        self._described = fingerprint

    def _describe_all(self):
        weights = self.program.weights
        experts = weights.reader.config["num_experts"]
        lanes = []
        for layer, planes in enumerate(weights._expert_banks):
            info = weights.device.export_expert_layer(planes[0], list(planes))
            lanes.append(bool(info.get("lanes", False)))
            entries = []
            for tensor, slots, ram in zip(planes, info["slot_planes"], info["ram"], strict=True):
                offset, total = weights._extents[tensor]
                entries.append((offset, total // experts, slots, list(ram)))
            self.session.set_layer(layer, list(info["places"]), entries)
        # D72 A3: layers whose slots hold lanes are read in place; only their misses are converted per prompt
        self.session.set_lane_slots(lanes)

    def map_tables(self):
        """Behind keep_token_tables: its pages are in the page cache, and this session reads the file through a view of its own."""
        if os.environ.get("SHIFTER_SYCL_WARM_TABLES", "1") != "0":
            self.session.map_tables()

    def trim(self):
        """Give the device memory the session keeps between prompts back to the driver (the next prompt pays for it again)."""
        self.session.trim()

    def _bind_states(self, n, slot=0):
        """Hand the SYCL session the device buffers of the engine state objects (GDN state and history, attention cache, QSA
        index stage) and the drafter's feature ring: it writes the state of sequence `slot` into them, in their final layouts, without a
        trip through the host. They are bound again when another sequence's prompt comes; the stage grows with the prompt (`n` rows: the prompt's, or the two windows' for a prompt
        that runs window by window)."""
        program = self.program
        kinds = {layer: program.config["layer_types"][layer] for layer in self.layers}
        attention = {layer: program._attention_state(layer, slot) for layer, kind in kinds.items() if kind != "linear_attention"}
        attention.update(requested(program, slot).caches())
        for layer, kind in kinds.items():
            if kind == "linear_attention":
                state, _ = program._gdn_entry(layer)
                key = (id(state), slot)
                if self._bound.get(layer) != key:
                    for role, buffer in zip(("rec", "conv"), state._prefill_buffers(slot), strict=True):
                        self.session.set_state(str(layer), role, *buffer)
                    self._bound[layer] = key
        ring = tap_ring(program, slot)
        if ring is not None and self._bound.get("features") != id(ring):
            self.session.set_state("features", "ring", *program.weights.device._export_rows(ring))
            self._bound["features"] = id(ring)
        for layer, (state, index) in attention.items():
            key = (id(state), id(index), n if index is not None else 0)
            bound = self._bound.get(layer)
            if bound is None or bound[:2] != key[:2] or bound[2] < key[2]:
                self.session.set_state(str(layer), "kv", *state._prefill_cache())
                if index is not None:
                    self.session.set_state(str(layer), "qsa", *index._prefill_stage(n))
                self._bound[layer] = key

    def _bind_media(self, slot):
        """Tell the session the images of the sequence whose prompt starts or goes on: their rows and the rotary position of every cell."""
        media = self.program.media_of(slot)
        if media is not self._media:
            self.session.set_media(*((np.empty((0, 3), np.int32), []) if media is None else (
                np.ascontiguousarray(media.positions, np.int32), [(span.start, np.ascontiguousarray(span.rows)) for span in media.spans])))
            self._media = media

    def prefill(self, ids, slot=0):
        with self.program._lock:        # this GPU's turn; the session's thread submits in it
            self.program.cancel_ahead()         # other sequences may have a step queued
            self.program.settle_drafter()
            return self._prefill(ids, slot)

    def _prefill(self, ids, slot):
        """Prefill a fresh slot; returns the last position's scores. The slot's state is imported window by
        window (a prompt of up to `max_tokens` is one window), when the session is not submitting work."""
        from time import perf_counter
        ids = np.asarray(ids, dtype="<i4")
        n = len(ids)
        if n < self.min_tokens:
            self.session.trim()          # the general prefill needs its own scratch inside the same budget
            self.last = {"fallback": "short", "tokens": n}
            return None
        features = requested(self.program, slot)
        if features.reader and not self.direct:
            self.last = {"fallback": "the reader of the final rows needs the direct state", "tokens": n}
            return None
        if slot and not self.direct:
            self.last = {"fallback": "a sequence beside others needs the direct state", "tokens": n}
            return None
        window = self.window(n)
        if window is None:
            self.session.trim()
            self.last = {"fallback": "long", "tokens": n}
            return None
        missed, fingerprint = self._residency()
        if not self.worth(n, missed):    # D65: the copies of the experts it lacks would cost more than the general prefill
            self.session.trim()
            self.last = {"fallback": "misses", "tokens": n, "missed_mib": missed >> 20}
            return None
        start = perf_counter()
        self._describe_experts(fingerprint)
        described = perf_counter()
        planes, parts = {}, {}

        def read(name, dtype):
            return planes[name].view(dtype)
        self.program.release_prefill_rows()                  # the general prefill's activation rows: idle while this runs
        freed = self.program.weights.device.trim_scratch()   # the general prefill's cached workspace: idle while this runs
        if self.ledger is not None:                          # the state of the sequence first: the session gets what it leaves
            self._bind_states(min(n, 2 * window) if window else n, slot)
        grant = self._grant(min(n, self.max_tokens))
        if grant is None and self.keep_memory and self.session.memory(False, False)["device"] > 0:
            self.session.trim()          # what it kept is the room it needs: give it back and ask again
            grant = self._grant(min(n, self.max_tokens))
        if grant is None:
            self.session.trim()          # the general prefill needs its own scratch inside the same budget
            g, need, others, growth = self._last_grant
            self.last = {"fallback": "grant", "general_scratch_freed": freed, "grant": g, "need": need, "others": others, "general_growth": growth}
            print("in-process prefill: grant", g >> 20, "MiB < need", need >> 20, "MiB (others", others >> 20, "growth", growth >> 20, ")", flush=True)
            return None
        begin_restore(self.program, n, slot)   # before anything is written: the slot must be fresh
        if self.direct:
            if self.ledger is None:
                self._bind_states(min(n, 2 * window) if window else n, slot)
        elif self._bound:
            self.session.clear_states()
            self._bound.clear()
        self._bind_media(slot)
        self.session.start(ids, window, list(features.layers), features.reader)
        error = None
        try:
            waited = 0.0
            layers = len(self.program.config["layer_types"])
            windows = -(-n // window) if window else 1
            for at in range(windows):
                rows = min(window, n - at * window) if window else n
                # The session returns the last layer of a window when its thread has stopped submitting; only then this thread
                # submits the kernels that adopt the window. Two threads submitting at once can deadlock in the driver.
                for layer in range(layers):
                    t = perf_counter()
                    planes.update(self.session.layer(at * layers + layer))
                    waited += perf_counter() - t
                with self.program.media_positions(slot, 0, n):       # the index blocks of an image turn by its positions
                    for layer in range(layers):
                        if self.direct:
                            adopt_layer(self.program, layer, n, read, parts,
                                        (at % 2 * window, rows, at == windows - 1) if window else None, slot)
                        else:
                            restore_layer(self.program, layer, n, read, parts, widened=True)
                    features.window(at % 2 * window if window else 0, at * window, rows)
            t = perf_counter()
            planes.update(self.session.layer(-1))
            waited += perf_counter() - t
            parts["wait"] = waited
            with self.program.media_positions(slot, 0, n):
                finish_restore(self.program, ids, read, parts, slot, features, self.direct)
        except BaseException as caught:   # the prefill thread is joined first: its own failure is the root cause
            error = caught
        try:
            result = self.session.finish()
        except BaseException as caught:   # the prefill thread's own failure is the root cause
            error = caught
        if error is not None:
            self._settle()
            if isinstance(error, MemoryError) and self.enforce and not self.fixed_share:
                # D52: the device budget is a hard limit. Give everything back, forget the half-written slot and let the caller
                # prefill through engine; remember that this length needs more than it had.
                held = self.session.memory(False, False)
                self.session.trim()
                self.program.reset()
                self.learned[n] = (self.learned.get(n, (0, 0))[0] + (256 << 20), max(self.learned.get(n, (0, 0))[1], held["arena"][2]))
                self.last = {"fallback": "memory", "grant": grant, "error": str(error)[:300]}
                return None
            if isinstance(error, MemoryError) and os.environ.get("SHIFTER_SYCL_GRANT_LOG"):
                for name in os.listdir("/proc/self/fdinfo"):
                    try:
                        text = open("/proc/self/fdinfo/" + name).read()
                    except OSError:
                        continue
                    if "drm-driver" in text:
                        print("drm fdinfo", name, " | ".join(l for l in text.splitlines() if l.startswith("drm-") and not l.startswith("drm-cycles")), flush=True)
                print("meminfo", " | ".join(l.strip() for l in open("/proc/meminfo") if l.split(":")[0] in ("MemFree", "MemAvailable", "Cached", "Unevictable", "Mlocked", "Shmem", "AnonPages")), flush=True)
            if isinstance(error, MemoryError):
                held = self.session.memory(False, True)
                mib = lambda b: round(b / 1048576)
                top = ", ".join(f"{where} {mib(b)} MiB x{n}" for _, where, b, n in held["sites"][:8])
                raise MemoryError(f"the SYCL prefill does not fit its grant of {mib(grant)} MiB: holds {mib(held['device'] + held['shared'])} MiB "
                                  f"(arena {[mib(v) for v in held['arena'][:3]]}); largest: {top}") from error
            raise error
        ran = perf_counter()
        held = self.session.memory(True, False)   # at the end of the prompt, before anything is given back (no site lists: they cost a few hundred us)
        self._settle(held)
        capacity, _, arena_peak = held["arena"][:3]
        outside, used = max(0, held["in_use_peak"] - capacity), arena_peak   # blocks in use, not the idle cache
        before = self.learned.get(n, (0, 0))
        self.learned[n] = (max(before[0], outside), max(before[1], used))
        if not self.keep_memory or window:
            self.session.trim()    # a prompt that ran window by window held its whole KV and index scratch: decode needs that room back
        trimmed = perf_counter()
        self.last = {key: result[key] for key in ("seconds", "miss_bytes", "file_bytes", "copied_dense_bytes")}
        self.last["trim"] = trimmed - ran
        self.last["general_scratch_freed"] = freed
        self.last["grant"] = grant
        self.last["memory_prompt"] = held
        if os.environ.get("SHIFTER_SYCL_PREFILL_LOG"):
            self.last["memory_after"] = self.session.memory(False)
        stats = result.get("stats", {})
        # session: everything after the description; restore: the import work (it overlaps the session); tail: what the import
        # still took after the SYCL work had drained.
        self.last.update(describe=described - start, session=ran - described, restore=sum(v for k, v in parts.items() if k != "wait"),
                         restore_parts=parts, tail=ran - described - stats.get("plan", 0.0) - result["seconds"])
        self.last["stats"] = stats
        self.last["copy_trace"] = result.get("copy_trace", [])
        self.last["host_trace"] = result.get("host_trace", [])
        self.last["repack_trace"] = result.get("repack_trace", [])
        if os.environ.get("SHIFTER_SYCL_PREFILL_LOG"):
            ms = lambda v: round(1e3 * v, 1)
            print(f"sycl prefill n={n}: wall {ms(trimmed - start)} ms = describe {ms(described - start)} + session {ms(ran - described)} "
                  f"(sycl work {ms(result['seconds'])}, plan {ms(stats.get('plan', 0.0))}, tail {ms(self.last['tail'])}) "
                  f"+ trim {ms(trimmed - ran)}; restore {ms(self.last['restore'])} ms; {self.last['restore_parts']}", flush=True)
            print("sycl prefill pool:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats.items()}, flush=True)
            print(f"sycl prefill device memory: process holds {device_bytes_held() / 2**30:.2f} GiB, session {(held['device'] + held['shared']) / 2**30:.2f} GiB, "
                  f"arena {[round(v / 2**20) for v in held['arena'][:3]]} MiB, cached device {held['cached_device'] >> 20} MiB shared {held['cached_shared'] >> 20} MiB", flush=True)
            if os.environ.get("SHIFTER_SYCL_SITES_LOG"):
                top = sorted(self.session.memory(False, True)["sites"], key=lambda site: -site[2])[:10]
                print("sycl prefill session memory by site:", ", ".join(f"{kind}:{where} {b >> 20} MiB x{count}" for kind, where, b, count in top), flush=True)
        if os.environ.get("SHIFTER_SYCL_PREFILL_LOG") and self.last["host_trace"]:
            starts = {int(layer): ms for layer, kind, ms in self.last["host_trace"] if int(kind) == 0}
            print("sycl prefill host: layer start (ms since the prompt began):",
                  " ".join(f"{layer}:{starts[layer]:.0f}" for layer in sorted(starts) if layer % 5 == 0 or layer == max(starts)), flush=True)
            print("sycl prefill host: layers 0-7 (layer.kind@ms):",
                  " ".join(f"{int(layer)}.{int(kind)}@{ms:.2f}" for layer, kind, ms in self.last["host_trace"] if int(layer) <= 7), flush=True)
        logits = np.asarray(result["logits"], dtype=np.float32)
        if os.environ.get("SHIFTER_SYCL_SAVE_LOGITS"):   # debug: the last position's logits of every prompt, for comparison with the resident runner
            np.save(f"{os.environ['SHIFTER_SYCL_SAVE_LOGITS']}.{n}.npy", logits)
        return logits


class StagePrefill:
    """The native prefill of a prompt that comes in chunks: of a stage of a split model, or of a whole model that serves other requests
    between the chunks. Chunk after chunk goes through the layers this card runs. The session keeps the state
    between the chunks of a prompt, and after each one the engine's own state is complete too: whatever this declines, the engine's
    general prefill continues. `runs` counts the chunks by the path they took: "" or why it was the general one."""

    LEAST, MOST, ALIGNED = 32, 8192, 128

    def __init__(self, native):
        self.native, self.program, self.session = native, native.program, native.session
        config = self.program.config
        self.layers, self.last_stage = native.layers, native.layers.stop == len(config["layer_types"])
        self.row_values = config["hc_count"] * config["hidden_size"]
        self.runs = {}
        self.held = None                # the slot whose prompt the session holds the state of, up to chunk_end

    def refusal(self, slot, ids, start, outputs):
        """Why the general prefill has to take this chunk, or ""."""
        program, count = self.program, len(ids)
        if count < self.LEAST:
            return f"fewer than {self.LEAST} tokens"
        if count > self.MOST:
            return f"more than {self.MOST} tokens"
        if start + count > program.capacity - 4:         # the session reads whole groups of four positions
            return "the prompt fills the context"
        if start and not (self.held == slot and self.session.chunk_end() == start):
            return "it continues a prompt that this prefill did not begin"
        if start % self.ALIGNED:
            return f"it begins inside a block of {self.ALIGNED} positions"
        if self.last_stage and any(row != count - 1 for row in outputs):
            return "it scores more than its last row"
        return ""

    # The shortest rest of a prompt that is worth handing the kept state over for (B70, SQ3: 462 tokens took 445 ms this way and 261 in the general prefill,
    # 929 tokens 288 to 335 against 398).
    WORTH = 512

    def lead(self, slot, start, count, outputs):
        """How many tokens of a prompt that goes on behind state this session does not hold the general prefill has to take before the session can go on
        from there; None where it holds the state, or where the handover is not worth it."""
        if not start or self.held == slot and self.session.chunk_end() == start and not start % self.ALIGNED:
            return None
        first = -start % self.ALIGNED
        rest = count - first
        if rest < self.WORTH or self.refusal(slot, range(rest), 0, [row - first for row in outputs]) or start + count > self.program.capacity - 4:
            return None
        return first

    def take_over(self, slot):
        """Go on from the engine's own state of this sequence, which ends at a multiple of ALIGNED: a chat's next turn, or a prefix that was kept."""
        program, native = self.program, self.native
        position = program.positions[slot]
        program.cancel_ahead()
        program.settle_drafter()
        self.leave(range(program.slots))
        found = planes(program, slot, self.layers)
        last = requested(program, slot).last()
        if last is not None:
            found["mtp.tap"] = bf16(last).tobytes()
        program.release_prefill_rows()
        program.weights.device.trim_scratch()
        native._bind_states(self.MOST, slot)
        native.lend(self.MOST)
        try:
            self.session.adopt(position, program.capacity - 4, found)
        finally:
            native._settle(self.session.memory(False, False) if native.ledger is not None else None)
        self.held = slot

    def leave(self, slots):
        """The engine goes on by itself with these sequences (decoding, a reset): the session's copy of the state is of no use any more."""
        if self.held is not None and self.held in slots:
            self.held = None
            long = self.session.chunk_end() > 4 * self.MOST
            self.session.drop_state()
            if long:
                self.session.trim()     # caches of a long prompt are large; decoding may want the room

    def run(self, slot, ids, start, rows, outputs):
        """The chunk's rows as BF16 bits, or on the last stage the scores of `outputs`. None: the general prefill has to take it."""
        outputs = outputs if self.last_stage else ()        # the chain names the wanted positions to every stage
        why = self.refusal(slot, ids, start, outputs)
        self.runs[why] = self.runs.get(why, 0) + 1
        if why:
            return None
        program, session, native = self.program, self.session, self.native
        weights, end = program.weights, start + len(ids)
        if not start:
            program.release_prefill_rows()
            weights.device.trim_scratch()
        order = weights.host_inputs.order - 1
        history = (list(program._history[slot]) + [int(token) for token in ids])[-order:] if order else []
        # Only the tokens of the chunk and the few before it are read; the others are placeholders.
        tokens = np.zeros(end, "<i4")
        before = list(program._history[slot])[-min(order, start):] if order and start else []
        tokens[start - len(before):start] = before
        tokens[start:] = ids
        features = requested(program, slot)
        layers = list(features.layers) if tap_ring(program, slot) is not None else []
        program.changes += 1
        program._failed = True
        native._bind_states(len(ids), slot)
        if not start or native.ledger is not None:      # what the state of the sequence leaves; a card with a ledger lends it for each chunk
            native.lend(self.MOST)
        native._bind_media(slot)
        exported, error, result = {}, None, None
        session.start_chunk(tokens, start, rows, self.row_values, bool(outputs), layers, program.capacity - 4, features.reader)
        self.held = slot
        try:
            # The last layer is returned when the session's thread has ended: only then does this one submit work.
            for layer in self.layers:
                exported.update(session.layer(layer))
            exported.update(session.layer(-1))
            read = lambda name, dtype: exported[name].view(dtype)
            with program.media_positions(slot, start, len(ids)):     # the index blocks of an image turn by its positions
                for layer in self.layers:
                    adopt_layer(program, layer, end, read, None, (0, len(ids), True), slot)
                if program.ple_layer in self.layers:
                    weights.device._import_prefill(None, program._ple_state(), None, None, end, _history(read, "ple"), b"", slot)
                if self.last_stage:                 # what the speculative method asked for, up to the end of this chunk
                    features.window(0, start, len(ids))
                    features.finish(ids, start, read)
        except BaseException as caught:
            error = caught
        try:
            result = session.finish()        # the session's own failure is the root cause
        except BaseException as caught:
            error = caught
        native._settle(session.memory(False, False) if native.ledger is not None else None)
        if error is not None:
            self.held = None
            raise error
        program._history[slot], program.positions[slot], program._failed = tuple(history), end, False
        native.last = {key: result[key] for key in ("seconds", "miss_bytes", "file_bytes", "copied_dense_bytes", "stats")}
        if not self.last_stage:
            return result["rows"]
        scores = np.asarray(result["logits"], np.float32)
        return scores.reshape(1, -1) if outputs else np.empty((0, program.config["vocab_size"]), np.float32)

    def warm(self, sizes=(8192, 64)):
        """The one-time costs of the first prompt (see SyclExecution.warm), taken at start-up."""
        program = self.program
        for size in sizes:
            count = min(size, program.capacity - 4) // 32 * 32
            if count < self.LEAST:
                continue
            ids = ((np.arange(count, dtype=np.int64) * 7919 + 1013) % 90000 + 1000).tolist()
            rows = None
            if self.layers.start:
                values = np.random.default_rng(size).standard_normal((count, self.row_values), np.float32)
                rows = (np.ascontiguousarray(values).view(np.uint32) >> 16).astype(np.uint16)
            self.run(0, ids, 0, rows, (count - 1,) if self.last_stage else ())
            program.reset()
        self.runs.clear()
