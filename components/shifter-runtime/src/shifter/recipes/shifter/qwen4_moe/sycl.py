"""Qwen4 on Intel GPUs: the SYCL engine's program, its execution and its recipe."""

from pathlib import Path
import os
import logging
import sys
from threading import RLock
from time import perf_counter
from uuid import UUID

import numpy as np

from shifter.configuration import sycl as sycl_config

from shifter.recipes.contracts import BatchFailureScope, ExecutionBatch, RecipePlan, SpeculativeProposal, SpeculativeVerification, StepResult, requested_context, requested_sequences, require_shapes
from shifter.recipes.contracts import SequenceCheckpoint
from shifter.recipes.prepared import prepare_execution
from shifter.recipes.types.memory.cache_arbitration import adapt_rounds
from shifter.recipes.types.memory.limits import MemoryRequest
from shifter.recipes.types.native_runtime import DRIVER_BYTES
from shifter.recipes.types.sycl.turn import turn_of
from shifter.recipes.target_head import TargetHead, refusal
from shifter.recipes.speculation import SerialSpeculation, SpeculationSession, device_candidates
from shifter.weights.adapters.ggml_qwen4 import PROFILE
from shifter.recipes.shifter.qwen4_moe.sycl_engine import SharedSyclExecution, SharedSyclProgram
from shifter.recipes.shifter.qwen4_moe.dflash2_policy import tuning_from
from shifter.recipes.shifter.qwen4_moe.sycl_dflash2 import DflashEngine, reads_sq4
from shifter.recipes.shifter.qwen4_moe.precision import Able, resolve as resolve_precision
from shifter.recipes.shifter.qwen4_moe.prepared_steps import PreparedSteps
from shifter.recipes.shifter.qwen4_moe.speculative import resolve as resolve_speculation
from shifter.recipes.types.memory.planner import CapacityError
from shifter.recipes.shifter.qwen4_moe.sycl_sampling import WIDTH as CANDIDATES
from shifter.recipes.shifter.qwen4_moe.sycl_speculation import SpeculationTargetMixin, lookup_needs, target_needs
from shifter.recipes.shifter.qwen4_moe.weight_layout import device_limit_bytes, expert_staging_slots, sequence_slot_bytes, snapshot_bytes
from . import sycl_checkpoint
from .sycl_prefill import session_off, stage_session_off
from .sycl_weights import PreparedWeights, compact_mixers, gdn_parameters, lane_formats, native_module
from shifter.recipes.types.host import cpu_team
from shifter.recipes.types.memory.offload import assignment_calibration, offload_parameters


_TEXT = "model.language_model."
logger = logging.getLogger(__name__)
NATIVE_PATH = "native SYCL"


def _bf16(values):
    words = np.asarray(values, dtype=np.float32).view(np.uint32)
    return ((words + np.uint32(0x7FFF) + ((words >> 16) & 1)) & np.uint32(0xFFFF0000)).view(np.float32)


def _from_bf16(words):
    return (words.astype(np.uint32) << 16).view(np.float32)


def _apply_pending(residual, pending, gates):
    streams = gates.shape[1]
    a = _bf16(_bf16(gates) / streams)
    scale = 2 * _bf16(1 / (1 + np.exp(-a)))
    return _bf16(residual + _bf16(scale[:, :, None] * _bf16(pending[:, None, :])))


_ROW_ZERO = np.zeros(1, dtype=np.int32)
_QSA_FULL_PROJECTION = sycl_config.overrides.full_qsa   # A/B switch: always project the index queries


PRECISION = Able("SYCL", decode=("a16",), kv=("int8-protected",), indexer=("bf16",))
# The dimensions that the kernels are written for. A model of another shape needs kernels of its own.
KERNEL_SHAPES = {"hidden_size": 2048, "hc_count": 4, "hc_lowrank": 256, "linear_num_key_heads": 16, "linear_num_value_heads": 32,
                 "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "num_attention_heads": 16,
                 "num_key_value_heads": 2, "head_dim": 256, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
                 "num_experts": 256, "num_experts_per_tok": 8, "ngram_size": 3, "indexer_head_dim": 128, "indexer_n_heads": 4, "indexer_kv_heads": 1}
MAX_SLOTS = 32          # sequences; a pass takes BATCH_LIMIT rows, more run in several, and memory decides how many fit


class SyclProgram(SharedSyclProgram, PreparedSteps, SpeculationTargetMixin):
    """Execute the packed model with explicit sequence state and scored positions."""

    # Chunks of at most this many tokens are queued as one batch per step: the regions
    # share a command buffer and the host waits only where it needs device results.
    BATCH_LIMIT = 8
    WIDE_LIMIT = 32             # rows of a verification step whose decode kernels read each weight once (`wide_decode` in the native module)
    # B70: up to 8 rows 2026-12-30, a DFlash2 round (7.07 ms and 0.70 a row) less its draft; the wider ones 2026-12-26.
    VERIFY_MS = {1: 6.4, 2: 7.1, 4: 8.5, 8: 11.2, 12: 20.6, 16: 23.3, 20: 28.3, 24: 31.0, 32: 40.8}
    DFLASH2_MS = 1.4
    # Hand queued work to the GPU every this many layers so recording overlaps execution.
    KICK_LAYERS = sycl_config.overrides.kick_layers
    # Decode steps submit early so the GPU starts while the host is still recording: after these layers (0-based),
    # then every KICK_LAYERS layers (an empty list keeps the fixed cadence).
    KICK_HEAD = sycl_config.overrides.kick_head
    # Large chunks are queued as well; their layers are long, so they are handed over more often.
    PREFILL_KICK_LAYERS = sycl_config.overrides.prefill_kick_layers
    PREFILL_BATCH = sycl_config.overrides.prefill_batch
    MAX_CHUNK = 8192
    DECODE_WORKSPACE_BYTES = 192 << 20       # beside the state, when the expert cache takes the rest of the card
    PARTIAL_WORKSPACE_BYTES = 3 << 30        # prompt scratch kept free when a bounded expert pool fills VRAM; as in working_bytes

    @classmethod
    def prefill_workspace_bytes(cls, width):
        """Prompt scratch of a stage whose prompts come in pieces of ``width`` tokens: half of it below the width at which its layers run in windows."""
        return cls.PARTIAL_WORKSPACE_BYTES if width >= 2688 else cls.PARTIAL_WORKSPACE_BYTES // 2

    def __init__(self, path, device_uuid, *, capacity, optimized_prefill=True, slots=1,
                 speculative_depth=0, speculative="mtp", dflash2_path=None, dflash2_tuning=None, batched_speculation=False, draft_head="auto", draft_depth=(True, ()),
                 dflash2_head_rows=None, memory=None, cpu_offload=False, cpu_team=None, offload=None, host_ledger=None, device_ledger=None, stage_stop=None, stage_first=0, draft_block_bytes=0, prompt_lookup=False, screened_head=1):
        self.stage_stop = stage_stop
        self.draft_block_bytes = draft_block_bytes      # of an MTP block that a layer split runs behind this stage
        self._host_stage_first = stage_first
        self.mtp = None
        self._lock = turn_of(device_uuid)      # shared with the native prefill and a vision encoder on this GPU, with no other GPU
        if speculative_depth and slots != 1 and not batched_speculation:
            raise ValueError("several sequences need batched speculation")
        if speculative not in ("mtp", "dflash2") or (speculative == "dflash2" and speculative_depth and not dflash2_path):
            raise ValueError("unsupported SYCL speculation method")
        def working_bytes(config):          # the state of the layers this card runs, not of the model
            return (3 << 30) + draft_block_bytes + slots * sequence_slot_bytes(
                config, capacity, self.MAX_CHUNK, owned=range(stage_first or 0, stage_stop or len(config["layer_types"]))) + (
                (slots - 1) * self._draft_cache_bytes(config, capacity) if speculative_depth and speculative == "mtp" else 0)
        def drafter_bytes(config):          # the least that the drafter needs, known before the weights are read
            owned = range(stage_first or 0, stage_stop or len(config["layer_types"]))
            return self._speculation_bytes(config, capacity, slots, target_needs(speculative, speculative_depth, dflash2_path, slots, direct_sq4=True), owned)
        self.weights = PreparedWeights(path, device_uuid, include_mtp=bool(draft_block_bytes) or bool(speculative_depth) and speculative == "mtp",
                                       memory=memory, working_bytes=working_bytes, drafter_bytes=drafter_bytes,
                                       cpu_offload=cpu_offload, slots=slots, capacity=capacity, host_ledger=host_ledger, device_ledger=device_ledger,
                                       stage_stop=stage_stop, stage_first=stage_first)
        self.optimized_prefill = optimized_prefill
        try:
            if cpu_team and cpu_team.cores:
                self.weights.device.configure_expert_team(cpu_team.cores, cpu_team.warm, cpu_team.active_us)
            self.weights.offload_parameters = offload
            if self.weights.planned_cache and self.weights.expert_bytes and not speculative_depth:
                self.weights.configure_expert_offloading(assignment_calibration("intel", offload))
            needs = target_needs(speculative, speculative_depth, dflash2_path, slots,
                                 direct_sq4=reads_sq4(self.weights.device))
            if prompt_lookup:
                needs = lookup_needs(needs, self.verify_limit)
            if needs:        # every drafter: only the optimized verifier's snapshot kernels are complete on SYCL
                self.weights.device.set_consistent_decode(True, optimized_verifier=True)
                # Reserve transient slots within the granted cache, not on top.
                self.weights.expert_staging_slots = expert_staging_slots(slots, needs.verification_rows)
            elif slots > 1:     # a step of one sequence and of several takes one arithmetic, so that a text does not depend on who else is served
                self.weights.device.set_consistent_decode(True, optimized_verifier=True)
            config = self.weights.reader.config
            self.config = config
            self.dense_limit = config["indexer_budget"] + config["indexer_compress_ratio"] - 1
            self.index_ratio = config["indexer_compress_ratio"]
            if not 0 < capacity <= min(config["max_position_embeddings"], 262144):
                raise ValueError("SYCL context exceeds the supported model capacity")
            self.capacity = capacity
            self.window_runs = {}       # (path, reason): verification passes, for the kernel report
            self.width = config["hidden_size"]
            self.streams = config["hc_count"]
            self.epsilon = config["rms_norm_eps"]
            self.ple_layer = config["ple_layer_ids"][0] - 1
            self.qk_heads = config["linear_num_key_heads"]
            self.v_heads = config["linear_num_value_heads"]
            self.v_width = config["linear_value_head_dim"]
            self.sigmoid_gdn = config["output_gate_type"] == "sigmoid"
            rope = config["rope_parameters"]
            self.theta = rope["rope_theta"]
            self.rotary = int(config["head_dim"] * rope["partial_rotary_factor"])
            if not 0 < slots <= MAX_SLOTS:
                raise ValueError(f"SYCL takes 1 to {MAX_SLOTS} sequence slots")
            statistics = self.weights.statistics()
            offloaded = bool(self.weights.cpu_expert_layers)
            alone = slots == 1 and not speculative_depth        # the replayed graphs of ordinary steps have an arithmetic of their own
            self.decode_graph = 2 if alone and not offloaded else 0
            self.verify_graph = (not offloaded and bool(speculative_depth) and speculative == "dflash2" and
                                 statistics.get("portable_int8_rows") == 8)
            self.overlap_verification_restore = self.verify_graph
            self.replay_mlp = alone and (
                (not offloaded and sycl_config.overrides.replay_mlp) or
                (offloaded and statistics.get("portable_int8_rows") == 8))
            if not speculative_depth and sycl_config.overrides.moe_join_rows != 16:
                self.weights.device.set_moe_rows(sycl_config.overrides.moe_join_rows)
            # On the M8 path host recording and GPU execution take comparable
            # time. Submit small batches throughout the step to avoid starvation.
            if ((not speculative_depth or speculative == "dflash2") and sycl_config.overrides.automatic_kicks and
                    statistics.get("portable_int8_rows") == 8):
                self.KICK_LAYERS = 2
                self.KICK_HEAD = ()
            self.slots = slots
            needed = statistics["device_bytes"] + slots * self.slot_bytes(capacity) + (3 << 30)
            if needs:
                needed += self._speculation_bytes(config, capacity, slots, needs, self.weights.owned_layers)
                if speculative == "mtp" and speculative_depth:          # the draft layer's cache of the other slots
                    needed += (slots - 1) * self._draft_cache_bytes(self.config, capacity)
            device_budget = statistics["device_buffer_limit_bytes"] or statistics["device_heap_bytes"]
            if device_budget and needed > device_budget:
                raise CapacityError(f"{slots} sequences of {capacity} tokens need {needed >> 20} MiB of device memory "
                                 f"for weights, per-sequence state and scratch. The budget is "
                                 f"{device_budget >> 20} MiB", needed=needed, available=device_budget)
            self.tap = None              # mtp: final residual rows [count][4 * 2048] of the latest advance(tap=True)
            self.tap_embedding = None    # mtp: its normalized token embeddings [count][2048]
            self.tap_count = 0
            self._snapshots_armed = False
            self.missed_passes = 0       # verification passes that were repeated because a chained kernel missed its input
            self._tap_embeddings = {}
            self.mtp = None
            self._tap_ring = None        # block drafter: bf16 ring [5][4096][2048] of the HyperConnection reads of the tap layers
            self._tap_slot = 0
            self._tap_rings = {}         # a layer split: one ring of the captured layers per sequence (enable_slot_taps)
            self._verify_slots = ()      # the sequences whose windows the current step verifies together
            self._prelude = []           # restores (count, position, slot) waiting for the next step (defer_restore)
            # The recurrent layers keep their state after every prefix of a verification step (see MtpEngine.verify).
            self.snapshot_slots = needs.snapshot_slots if needs else 0
            self.verification_rows = needs.verification_rows if needs else 0
            self._gdn_layers = {}
            self._attn_shared = {}
            self._attn_states = {}
            self._attn_arenas = {}
            self._kept_prefix = {}      # slot -> its last checkpoint (sycl_checkpoint), held by the prefix cache only
            self._rows = {}
            self._index_rows = None
            self._logit_rows = None
            self._ple = None
            self._history = [()] * slots
            self.positions = [0] * slots
            self._slot = 0
            self._slot_list = ()
            self._failed = False
            self._batched = False
            self._tokens = 0
            if speculative_depth and speculative == "mtp" and slots > 1:
                from .sycl_batched_mtp import BatchedMtp
                self.mtp = BatchedMtp(self, speculative_depth, draft_head, *draft_depth)
            elif speculative_depth and not batched_speculation:
                if speculative == "dflash2":
                    self.mtp = DflashEngine(self, speculative_depth, dflash2_path, dflash2_tuning,
                                            **({} if dflash2_head_rows is None else {"head_rows": dflash2_head_rows}))
                    self.mtp.prepare()
                else:
                    from shifter.recipes.shifter.qwen4_moe.sycl_mtp import MtpEngine
                    self.mtp = MtpEngine(self, speculative_depth, draft_head, *draft_depth)
            # Every slot's state exists before anything is sized by what is free: the expert cache, the prompt's staging ring, the pieces
            # of a prompt that the start-up run settles on. A sequence that comes later takes nothing more.
            self.create_sequence_state(stage_first or 0, stage_stop or len(config["layer_types"]))
            if self.weights.expert_bytes and self.weights.strict_partial:
                self.weights.prepare_partial(self.PARTIAL_WORKSPACE_BYTES)
            self._fit_screened_head(screened_head, device_budget - needed if device_budget and needs else 0)
            self.keep_token_tables()
        except BaseException:
            self.close()
            raise

    SCREENED = TargetHead()     # the plan that every backend shares (recipes/target_head.py)
    screened_head_state = {}    # what decided whether the copy was made
    screened = 0                # 1: greedy windows score the vocabulary with the head's 1-bit copy first; 2: and the packed head checks them
    _screen_audit = None        # with 2: rows, best row listed, same best row, listed rows, passes, listed scores that differ

    def _fit_screened_head(self, setting, room):
        """The copy only saves time, so it takes what nothing else asked for: `room` is what the budget leaves behind everything."""
        weights = self.weights
        if self.stage_stop is not None:         # another stage has the head
            return
        view, index = weights._view("lm_head.weight", None, None), weights._tensor_indices
        needed = weights.device.screened_head_bytes(view.rows)
        self.screened_head_state = state = {
            "setting": setting, "bits": view.bits, "verifies": True, "whole": not view.first_row and view.rows == self.config["vocab_size"],
            "on_card": True, "experts_on_card": not self._experts_off_card(), "needed": needed, "room": room, "bytes": 0,
            "kernel": weights.device.screens_head(view.columns, view.rows, view.bits, bool(view.signs))}
        if refusal(**state):
            return
        weights.device.fit_screened_head(index[view.weights], index[view.scales or view.weights], index[view.signs], view.columns, view.rows,
                                         view.bits, self.SCREENED.margin)
        state["bytes"] = needed
        self.screened, self._screen_audit = setting, [0] * 6

    def _audit_screened_head(self, mixed, screened, best, count):
        """Compare a screened pass with the packed head's scores of the same hidden rows."""
        device, vocab, audit = self.weights.device, self.config["vocab_size"], self._screen_audit
        listed = np.asarray(device.screened_rows(), dtype=np.int64)
        full = device.create_rows(count * vocab)
        self.weights.project_packed("lm_head.weight", (), resident_input=mixed, resident_output=full)
        exact = device.argmax_rows(full, count, vocab)
        every = list(range(count))
        a = np.asarray(device.read_rows(full, every, vocab), dtype=np.float32).reshape(count, vocab)[:, listed]
        b = np.asarray(device.read_rows(screened, every, vocab), dtype=np.float32).reshape(count, vocab)[:, listed]
        audit[0] += count
        audit[1] += int(np.isin(exact, listed).sum())
        audit[2] += int((np.asarray(exact) == np.asarray(best)).sum())
        audit[3] += len(listed)
        audit[4] += 1
        audit[5] += int((a.view(np.uint32) != b.view(np.uint32)).sum())

    def report_screened_head(self):
        if self._screen_audit and self._screen_audit[4]:
            rows, listed, same, again, passes, differ = self._screen_audit
            print(f"screened head: {rows} rows, best row listed {listed}, same best row {same}, {again / passes:.1f} rows scored again a pass, "
                  f"{passes} passes, {differ} listed scores differ", file=sys.stderr, flush=True)
            self._screen_audit = [0] * 6

    def keep_token_tables(self):
        """D78: the host tables (embedding and Engram rows) stay in the page cache as a whole: most rows of a verification window were file reads
        otherwise (0.45 ms of every DFlash2 round from an SSD). Blocks for the bytes that are missing (3 s for the whole table from an SSD) and
        costs nothing where none are. Experts read for RAM go through the same cache and push the tables out (SQ6_K_XL: 0.2% were left), so
        this belongs behind every step that reads them. SHIFTER_SYCL_WARM_TABLES=0 skips it."""
        if os.environ.get("SHIFTER_SYCL_WARM_TABLES", "1") != "0" and self.weights.device is not None:
            warmed = self.weights.device.warm_token_tables()
            if os.environ.get("SHIFTER_SYCL_TOKEN_TIMES"):
                print(f"host tables warmed: {warmed >> 20} MiB read", flush=True)

    _prefetch = None; _marking = False      # no weight prefetch on a second queue here (sycl_engine.py, prepared_steps.py ask)

    def _draft_cache_bytes(self, config, capacity):
        """The MTP block's attention cache and sparse index for one sequence."""
        return sequence_slot_bytes(config, capacity, self.MAX_CHUNK, owned=(config["layer_types"].index("full_attention"),))

    @classmethod
    def _speculation_bytes(cls, config, capacity, slots, needs, owned):
        """The draft layer's cache, the recurrent-state snapshots and the drafter's own buffers. Every slot keeps a copy of its
        recurrent state and, for each row of a window, 192 KiB of inputs and history."""
        if not needs:
            return 0
        return (sequence_slot_bytes(config, capacity, cls.MAX_CHUNK, owned=owned) // 4 + (256 << 20) + needs.device_bytes + max(
            snapshot_bytes(config, needs.snapshot_slots, owned=owned),
            slots * snapshot_bytes(config, 1 - (-needs.snapshot_slots * 3 // 32), owned=owned)))

    def slot_bytes(self, capacity):
        """Device bytes of one sequence slot: GDN arena rows, protected KV cache and the sparse index."""
        return -(-self.draft_block_bytes // self.slots) + sequence_slot_bytes(
            self.config, capacity, self.MAX_CHUNK, owned=self.weights.owned_layers, host_qsa=self.weights.host_qsa_layers)

    def _prefill_sizes(self):
        return [size for size in self._rows if size != "wide" and size > self.BATCH_LIMIT]

    def _prompt_workspace_bytes(self):
        # The native prefill reserves its own share (allocate_decode_cache), which the general one runs in too.
        return 0 if getattr(self.weights, "external_prefill_bytes", 0) else self.PARTIAL_WORKSPACE_BYTES

    def release_prefill_rows(self):
        """Drop the activation rows sized for prefill chunks (the decode-sized sets stay). The in-process SYCL prefill has
        its own activations: while it runs these would only hold device memory (~1 GB at 8,192 tokens) that the expert
        cache can use instead. A later SYCL prefill allocates them again."""
        for size in self._prefill_sizes():
            del self._rows[size]
        if self._index_rows is not None and not self._slot_list:
            self._index_rows = None

    def prefill_rows_bytes(self):
        """Device bytes of the prefill-sized rows release_prefill_rows gives back."""
        total = sum(rows.nbytes for size in self._prefill_sizes() for rows in self._rows[size])
        return total + (self._index_rows.nbytes if self._index_rows is not None and not self._slot_list else 0)

    def _decodes(self, count):
        """Whether a step of `count` rows runs the decode kernels."""
        return self._wide or count <= self.BATCH_LIMIT

    @property
    def verify_limit(self):
        """Rows of one verification pass: the wide kernels read resident experts in their one layout."""
        weights = self.weights
        resident = weights is not None and not weights.cpu_expert_layers
        return self.WIDE_LIMIT if resident and hasattr(weights.device, "wide_decode") else self.BATCH_LIMIT

    def _step_rows(self, count):
        """Device rows of one step: residual, hidden, pending, gates, mixed head input, Engram inputs."""
        step = count
        if self._wide:          # one allocation for every wide step, without the prefill's bf16 rows
            count, key = self.WIDE_LIMIT, "wide"
        else:
            key = count
        rows = self._rows.pop(key, None)
        if rows is not None:
            self._rows[key] = rows      # the sets are kept in the order of their last use
        else:
            device = self.weights.device
            width, streams = self.width, self.streams
            # A large set takes 1 GB at 8,192 tokens, and the steps that used the others have finished: hold only one.
            if count > self.BATCH_LIMIT and not self._wide:
                for stale in self._prefill_sizes():
                    del self._rows[stale]
            rows = (device.create_rows(count * streams * width), device.create_rows(count * width),
                    device.create_rows(count * width), device.create_rows(count * streams),
                    device.create_rows(count * width), device.create_rows(count * 2048),
                    device.create_rows(count * streams * width), device.create_rows(count * width))
            # The producers of a block may store its pending update as bf16 when the HyperConnection chain reads it.
            try:
                rows[2].update_bf16_ok = not self._wide
            except AttributeError:   # a runtime module without the bf16 update path
                pass
            if count > self.BATCH_LIMIT and not self._wide and device.bf16_residual_supported(count) and compact_mixers(self.weights.reader.banks):
                # Prefill chunks keep the residual as bf16 after the Engram layer: its values are bf16-valued, so
                # nothing changes numerically and the HyperConnection chain moves half the bytes.
                rows += (device.create_rows_bf16(count * streams * width),)
            self._rows[key] = rows
        if self._wide:
            width, streams = self.width, self.streams
            for row, per_token in zip(rows, (streams * width, width, width, streams, width, 2048, streams * width, width),
                                      strict=True):
                self.weights.device.fit_rows(row, step * per_token)
        return rows

    def _forward(self, count, rows, scores, greedy=False, tap=False):
        """Run all layers on rows already holding the embedded tokens; returns logits of the scored rows
        (or, for greedy decode steps, the chosen token of every row without reading the logits back).
        With `tap` the final residual streams of every row stay in `self.tap` (speculative decoding)."""
        residual, hidden, pending, gates, mixed, ngrams, key_rows, value_rows = rows[:8]
        compact = rows[8] if len(rows) > 8 else None
        active = residual
        device = self.weights.device
        if self._host_stage_first and compact is not None:
            device.convert_residual(residual, compact, True)
            active = compact
        graph = 0
        order = self._slot_list
        ring = self._tap_ring if self._tap_ring is not None else self._tap_rings.get(self._slot)
        if (self.verify_graph and greedy and self._snapshots_armed and not order and self._batched and
                self._slot == 0 and not self._verify_slots and not self._marking and self.capacity <= self.dense_limit and count > 1 and
                ring is not None and self._logit_rows is not None and self._ple is not None and
                len(self._gdn_layers) == 30 and sum(slot == 0 for _, slot in self._attn_states) == 10):
            layer_types = self.config["layer_types"]
            states = [self._gdn_layers[i][0] for i, kind in enumerate(layer_types) if kind == "linear_attention"]
            attention = [self._attn_states[i, self._slot][0] for i, kind in enumerate(layer_types)
                         if kind != "linear_attention"]
            graph = device._verify_graph(self.positions[self._slot], count, self._ple, states, attention,
                                         [*rows[:8], self._logit_rows, ring])
        elif (self.decode_graph and greedy and order and len(order) == count and self._batched and
                not self._marking and not tap and self._tap_ring is None and not self._tap_rings and
                all(self.positions[slot] < self.dense_limit for slot in order) and
                self._ple is not None and self._logit_rows is not None):
            # One replayable command buffer per slot list: the rows of the step are the slots in `order`.
            kinds = self.config["layer_types"]
            linear = [layer for layer, kind in enumerate(kinds) if kind == "linear_attention"]
            full = [layer for layer, kind in enumerate(kinds) if kind != "linear_attention"]
            try:
                gdn_states = [self._gdn_layers[layer][0] for layer in linear]
                entries = [self._attn_states[(layer, slot)] for layer in full for slot in order]
            except KeyError:
                entries = None       # a layer or slot that has not run yet: record this step normally
            if entries is not None:
                graph = device._decode_graph(
                    [self.positions[slot] for slot in order], self.decode_graph, self._ple, gdn_states,
                    [state for state, _ in entries], [index for _, index in entries if index is not None],
                    [*rows[:8], self._logit_rows] + ([] if self._index_rows is None else [self._index_rows]),
                    list(order))
        if graph == 2:
            return np.asarray(device.argmax_rows(self._logit_rows, count,
                                                 self.config["vocab_size"]), dtype=np.int64)
        has_update = False
        expert_layers = self._prefill_expert_layer_limit(count, scores, greedy, tap)
        # The card is idle when a verification window begins, so its first launches go out in small pieces (SHIFTER_VERIFY_ENTRY_KICKS=0: not)
        early = (self._batched and self._snapshots_armed and not graph and not getattr(self, "_defer_kicks", False)
                 and os.environ.get("SHIFTER_VERIFY_ENTRY_KICKS", "1") != "0")
        if early:
            self.weights.kick()
        layer_mark = self._layer_mark          # a captured pass is told where each layer begins
        for layer, kind in enumerate(self.config["layer_types"]):
            if layer < self._host_stage_first:
                continue
            if layer == self.stage_stop:
                break
            if layer_mark:
                layer_mark(layer)
            if layer == self.ple_layer:
                if has_update:
                    device.apply_pending(residual, pending, gates, self.streams,
                                         self.width, count)
                self._engram_resident(residual, ngrams, key_rows, value_rows, count)
                has_update = False
                if compact is not None:
                    device.convert_residual(residual, compact, True)
                    active = compact
            self._mix(layer, "attn", active, pending, gates, hidden, has_update)
            if early and layer == 0:
                self.weights.kick()
            if (self._tap_ring is not None or self._tap_rings) and layer in self.TAP_LAYERS:
                self._record_tap(layer, hidden, count)
            forward = self._gdn if kind == "linear_attention" else self._attention
            forward(layer, hidden, pending)
            if layer >= expert_layers:
                break
            if early and layer < 2:
                self.weights.kick()
            if not (count == 1 and self._batched and
                    self.replay_mlp and
                    device._try_mlp(layer, active, pending, gates, hidden)):
                self._mix(layer, "mlp", active, pending, gates, hidden, True)
                # diagnostic: SHIFTER_SYCL_MOE_REPEAT=n runs the (idempotent) MoE block n times back to back
                for _ in range(int(os.environ.get("SHIFTER_SYCL_MOE_REPEAT", "1"))):
                    self.weights.run_moe_decode(layer, (), resident_input=hidden, resident_output=pending, a8=self.optimized_prefill,
                                                prefetch=self.weights.prefetch_operand(layer + 1) if self._decodes(count) and layer + 1 != self.stage_stop else None,
                                                offload_decode=bool(self._slot_list) or self._snapshots_armed)
            has_update = True
            kick = self.KICK_LAYERS if self._decodes(count) else self.PREFILL_KICK_LAYERS
            if early and layer < 1:
                self.weights.kick()
            elif self._batched and kick and not getattr(self, "_defer_kicks", False) and (
                    layer in self.KICK_HEAD if self._decodes(count) and layer <= max(self.KICK_HEAD, default=-1)
                    else (layer + 1) % kick == 0):
                self.weights.kick()
        if layer_mark:
            layer_mark(len(self.config["layer_types"]))
        vocab = self.config["vocab_size"]
        mixed_ready = False
        if tap or self.stage_stop is not None:
            if compact is None:
                device.apply_pending(residual, pending, gates, self.streams, self.width, count)
            else:
                # the head mixer applies the pending update to the bf16 residual in place; widen it afterwards
                self._mix_head(active, pending, gates, mixed, True)
                device.convert_residual(residual, compact, False)
                mixed_ready = True
            has_update = False
            if self._recording_ahead:
                device.record_rows_read(residual)
                return None
            if self.stage_stop is not None:
                return device.read_rows(residual, list(range(count)), self.streams * self.width)
            self.tap, self.tap_count = residual, count
        if greedy and self._decodes(count):
            if not mixed_ready:
                self._mix_head(active, pending, gates, mixed, has_update)
            if self._recording_ahead:
                return self._record_tail(mixed)
            if count == 1 and getattr(self, "parallel_head", None) is not None:
                return self.parallel_head(mixed)
            logits = self._logits_rows(count)
            screened = self.screened and 2 <= count <= self.SCREENED.rows
            if screened:
                device.project_screened(mixed, logits)
            else:
                self.weights.project_packed("lm_head.weight", (), resident_input=mixed, resident_output=logits)
            if graph == 1:
                device._finish_graph(False)
            best = np.asarray(self.weights.device.argmax_rows(logits, count, vocab), dtype=np.int64)
            if screened and self.screened == 2:
                self._audit_screened_head(mixed, logits, best, count)
            return best
        if scores and self._decodes(count):
            if not mixed_ready:
                self._mix_head(active, pending, gates, mixed, has_update)
            if self._device_sample is not None:         # the best penalized scores of every row; the rows stay here
                logits = self._logits_rows(count)
                self.weights.project_packed("lm_head.weight", (), resident_input=mixed, resident_output=logits)
                self._device_sample.record(logits)
                return np.empty((0, vocab), dtype=np.float32)
            if self.replay_mlp and count == 1 and self.weights.cpu_expert_layers:
                # Keep the SQ6 kernel's scattered stores in VRAM. Read back
                # the scored row with a single contiguous transfer.
                logits = self._logits_rows(count)
                self.weights.project_packed("lm_head.weight", (), resident_input=mixed, resident_output=logits)
                return device.read_rows(logits, list(scores), vocab).reshape(len(scores), vocab)
            every = np.asarray(self.weights.project_packed("lm_head.weight", (), resident_input=mixed), dtype=np.float32)
            return every.reshape(count, vocab)[list(scores)]
        if scores:
            # Mix the head input on the device and read back only the scored rows (not all `count` of them).
            if not mixed_ready:
                self._mix_head(active, pending, gates, mixed, has_update)
            chosen = np.asarray(self.weights.device.read_rows(mixed, list(scores), self.width),
                                dtype=np.float32).reshape(len(scores), self.width)
            return self._project("lm_head.weight", chosen, vocab)
        return np.empty((0, vocab), dtype=np.float32)

    # Target layers (0-based) whose block input (the HyperConnection read before the token mixer) the DFlash2 drafter reads: the
    # inputs of layers 20, 24, 28, 32 and 36, i.e. the outputs of the layers 19, 23, ... that the drafter's config names.
    TAP_LAYERS = {20: 0, 24: 1, 28: 2, 32: 3, 36: 4}
    TAP_POSITIONS = 4096
    chain_turn = 0              # verification passes so far; and what the last one was: off, edges, plan, recorded, left or void
    chain_form = "off"
    _in_place = False           # form shipped: this pass writes over what it reads, as with SHIFTER_VERIFY_REPEAT=0
    _pass_mark = None           # host state at the start of the last repeatable verification pass
    _capture_seen = None        # verification passes of each width, for SHIFTER_VERIFY_CAPTURE
    _layer_mark = None          # while a pass is captured: tells the recorder the layer
    _native_listed = None       # verification passes of each width, for the native launch list (SHIFTER_NATIVE_VERIFY=1)
    pair_gemvs = False          # the drafter projections of two sequences in one launch: no SYCL kernels yet
    _device_sample = None       # what chooses the sampling candidates of the pass that runs (sycl_sampling.py)

    def _consistent_windows(self):
        # Single-token steps take the verifier's arithmetic, so without the replayed graphs of ordinary decode, and the
        # snapshots take its shared-memory kernels.
        self.weights.device.set_consistent_decode(True, optimized_verifier=True)
        self.decode_graph, self.replay_mlp = 0, False

    def _logits_rows(self, count):
        rows = self._logit_rows
        if rows is None:
            # one pass over several sequences takes more rows than one sequence's window
            together = self.group_limit if self.slots > 1 and self.verification_rows else min(self.slots, self.step_limit)
            rows = self._logit_rows = self.weights.device.create_rows(
                max(self.BATCH_LIMIT, self.verification_rows, together) * self.config["vocab_size"])
        return rows

    @property
    def repeatable_passes(self):
        """Whether a verification pass changes nothing that it reads, so it can be run again from its first launch and
        a row of a draft tree can start from any other's state; SHIFTER_VERIFY_REPEAT=0 turns it off."""
        return any(getattr(state, "repeatable", False) for state, _ in self._gdn_layers.values())

    def settle_histories(self):
        """Record what the last commit left to do for repeatable passes, once; whether there was something."""
        if not self.repeatable_passes:
            return False
        settled = type(next(iter(self._gdn_layers.values()))[0]).settle_histories([state for state, _ in self._gdn_layers.values()])
        return any([state.settle_history() for state in self._engram_states()]) or settled

    def _engram_states(self):
        """The Engram state, if this layer range has the Engram layer."""
        return [self._ple_state()] if (self._host_stage_first or 0) <= self.ple_layer < (self.stage_stop or len(self.config["layer_types"])) else []

    def restore_verified(self, count, position, slot=0, path=()):
        """Record the device restore of the recurrent state after `count` window tokens (the caller owns the submission, so the restore can ride with
        other work). `path`: their rows, where they are not the first ones of the window."""
        states = [state for state, _ in self._gdn_layers.values()]
        if states:
            type(states[0]).restore_snapshots(states, count, slot, position, sum(row << 4 * place for place, row in enumerate(path)))
        for state in self._engram_states():             # the history behind row n is at place n + 1
            state.restore_snapshot(path[-1] + 1 if path else count, slot, position)

    def _begin_repeatable_pass(self):
        # Whatever the last commit left to do belongs before the pass: it must be done once, a repetition starts after it.
        if self.settle_histories() and self._batched:
            self.weights.kick()
        in_place = self._turn_form() == "shipped"
        if in_place != self._in_place:
            for state in (*self._engram_states(), *(state for state, _ in self._gdn_layers.values())):
                state.in_place(in_place)
            self._in_place = in_place
        if in_place:
            self._pass_mark = None
            return
        self._pass_mark = (tuple(self.positions), [tuple(h) for h in self._history])
        for state in self._engram_states():
            state.mark_pass()
        if states := [state for state, _ in self._gdn_layers.values()]:
            type(states[0]).mark_all(states)

    _window_ready = False       # prepare_window has done what the next verification window needs of this program, whatever its tokens
    _pass_marked = False        # ... and this window took it: its pass is marked already

    def prepare_window(self):
        """What a verification window needs before its tokens are known, for the time in which the card drafts: the snapshots armed and the pass
        marked. The caller has recorded what the last commit left. Any other pass drops it (`cancel_ahead`)."""
        with self._lock:
            self.arm_snapshots(True)
            if self._snapshots_armed and self.repeatable_passes:
                self._begin_repeatable_pass()
                self._window_ready = True

    def begin_window(self):
        with self._lock:
            self._pass_marked, self._window_ready = self._window_ready, False
            if not self._pass_marked:
                self.arm_snapshots(True)

    def cancel_ahead(self):
        if self._window_ready:              # a pass that is no verification window follows
            self._window_ready = False
            self.arm_snapshots(False)
        super().cancel_ahead()

    def _capture_pass(self, count):
        """SHIFTER_VERIFY_CAPTURE=n: record the n-th verification pass of 2, 4 and 8 rows, run it again and compare what it wrote
        (captured_pass.h). Returns whether this pass is being recorded."""
        wanted = int(os.environ.get("SHIFTER_VERIFY_CAPTURE", "0") or 0)
        if not wanted or count not in (2, 4, 8) or not self._snapshots_armed or not self.repeatable_passes:
            return False
        if self._capture_seen is None:
            self._capture_seen = {}
        self._capture_seen[count] = seen = self._capture_seen.get(count, 0) + 1
        if seen != wanted:
            return False
        if self._batched:
            self.weights.kick()     # the restore and the settled histories are not part of the pass
        rows = [*self._step_rows(count), getattr(self, "_logit_rows", None), self._index_rows]
        self.weights.device._capture_begin(count, [each for each in rows if each is not None])
        self._layer_mark = self.weights.device._capture_layer
        return True

    def _native_list(self, count):
        """SHIFTER_NATIVE_VERIFY=1: beside the fourth verification pass of each width (the first ones upload
        small operands and row maps), build the native launch list of the same
        pass (types/sycl/intel/native/pass/verify.h). Returns whether this pass is being listed; nothing of the list runs."""
        if os.environ.get("SHIFTER_NATIVE_VERIFY") != "1" or not self._snapshots_armed or not self.repeatable_passes or self._slot_list:
            return False
        if self._native_listed is None:
            self._native_listed = {}
        if not 2 <= count <= 8:
            return False
        self._native_listed[count] = seen = self._native_listed.get(count, 0) + 1
        if seen != 4:
            return False
        device = self.weights.device
        refused = device._native_begin(count, len(self.config["layer_types"]), self.ple_layer, 1, True,
                                      len(self.weights.cpu_expert_layers))
        if refused:
            print(f"native list of {count} rows: the present path takes the pass ({refused})", flush=True)
            return False
        capture_mark = self._layer_mark

        def mark(layer):
            if capture_mark:
                capture_mark(layer)
            device._native_layer(layer)

        self._layer_mark = mark
        return True

    def _turn_form(self):
        forms = os.environ.get("SHIFTER_NATIVE_CHAIN", "readers").split(",")
        return forms[self.chain_turn % len(forms)]

    def _experts_off_card(self):
        return bool(self.weights.expert_bytes or self.weights.cpu_expert_layers)

    def window_refusal(self):
        """Why no verification pass of this program runs with read-ahead, or ""."""
        if self._experts_off_card():
            return "experts are not all in this card's memory"
        if self._turn_form() in ("", "off"):
            return "SHIFTER_NATIVE_CHAIN=off"
        if self._gdn_layers and self.snapshot_slots and not self.repeatable_passes:
            return "verification passes are not repeatable"
        return ""

    def _chain_pass(self, count):
        """The launches of a verification pass go to the native chain (native/core/live.h): launches side by side, with the next weights read
        ahead. It needs passes that can be repeated and every weight on the card; `window_runs` counts what ran and why. For
        measurements SHIFTER_NATIVE_CHAIN names another form (off: none), or several with commas (off,readers) that take turns from
        pass to pass: `chain_turn` counts the passes, `chain_form` is what the last one was. The form `shipped`, to measure the
        price of repeatable passes, is a pass that cannot be repeated, on the engine's queue."""
        form = self._turn_form()
        self.chain_turn += 1
        self.chain_form = "shipped" if form == "shipped" and self._in_place else "off"
        if not self._snapshots_armed or count < 2:
            return
        reason = self.window_refusal() or ("more than 8 rows" if count > 8 else "" if self._batched else "the pass is not batched")
        if form == "shipped":
            reason = "SHIFTER_NATIVE_CHAIN=shipped"
        path = ("read-ahead", "") if not reason else ("one queue", reason)
        self.window_runs[path] = self.window_runs.get(path, 0) + 1
        if reason:
            return
        self.weights.kick()         # the restore and the settled histories are not part of the pass
        self.weights.device.chain_begin(count, form)
        self.chain_form = form

    def return_to_pass(self):
        """Take the host back to the start of the last repeatable verification pass, whatever part of it the card has run (the
        card must be idle or done with it). The caller then runs the same window again."""
        with self._lock:
            if self._pass_mark is None:
                raise RuntimeError("no repeatable verification pass")
            positions, histories = self._pass_mark
            for slot, (position, history) in enumerate(zip(positions, histories, strict=True)):
                self.changes += 1
                self.positions[slot] = position
                self._history[slot] = history
                self.truncate_attention(position, slot)
            for state in (*self._engram_states(), *(state for state, _ in self._gdn_layers.values())):
                state.return_to_mark()
            self._failed = False

    def _run(self, count, enter, scores, greedy=False, tap=False):
        """One pass. Only a repeatable verification pass may chain its kernels; when one of them missed its input, whatever the pass
        returned is dropped and the pass runs again, not chained."""
        if not (self._snapshots_armed and self.repeatable_passes):
            return self._run_once(count, enter, scores, greedy, tap)
        device = self.weights.device
        device.chain_pause(False)
        try:
            result = self._run_once(count, enter, scores, greedy, tap)
        finally:
            device.chain_pause(True)
        if not device.chain_missed():
            if self.chain_form not in ("off", "shipped"):
                self.chain_form = device.chain_ran()        # no lane has work left: the next pass may have another form
            return result
        self.chain_form = "void"
        self.missed_passes += 1
        logger.warning("A chained kernel of a verification pass at position %d missed its input: the pass runs again without chaining (%d so far).",
                       self.positions[self._slot], self.missed_passes)
        self.return_to_pass()
        result = self._run_once(count, enter, scores, greedy, tap)
        if device.chain_missed():
            raise RuntimeError("a verification pass without chaining reported a missed input")
        return result

    stage_prefill = None        # sycl_prefill.StagePrefill: the native prefill of a layer range
    chunk_prefill = None        # the same of a whole model, for prompts that come in chunks

    def native_rows(self, slot, ids, start, rows, outputs):
        """A prompt chunk of a stage through the native prefill: its rows (or the last stage's scores), None when it has to take the
        general one. `rows`: from the stage before, BF16 bits or FP32. The caller holds the lock."""
        if self.stage_prefill is None or len(ids) <= self.BATCH_LIMIT:
            return None
        self.cancel_ahead()
        return self.stage_prefill.run(slot, ids, start, rows, tuple(outputs))

    def reset(self, slot=None):
        super().reset(slot)
        if chunks := self.stage_prefill or self.chunk_prefill:
            with self._lock:
                chunks.leave(range(self.slots) if slot is None else (slot,))

    def _run_once(self, count, enter, scores, greedy=False, tap=False):
        self.cancel_ahead()
        if chunks := self.stage_prefill or self.chunk_prefill:
            chunks.leave(self._verify_slots or self._slot_list or (self._slot,))
        self.settle_drafter()
        device = self.weights.device
        self.weights.begin_pass("verify" if self._snapshots_armed or self._verify_slots else
                                "decode" if count == 1 or self._slot_list else "prefill")
        self._tokens = count
        self.changes += 1
        self._failed = True
        capturing = listing = False
        try:
            self._batched = (self._decodes(count) or self.PREFILL_BATCH) and self.weights.begin_batch()
            if isinstance(self.mtp, DflashEngine):
                self.mtp.launch_pending_restore(self._batched)
            self._marking = False
            if self._prelude:
                # A committed window's rollback rides at the head of this step's submission.
                if not self._batched:
                    self.flush_restores()
                pending, self._prelude = self._prelude, []
                for restore in pending:
                    self.restore_verified(*restore)
                if self._batched and self.overlap_verification_restore:
                    self.weights.kick()             # the restore runs while the host gathers this step's Engram rows
            marked, self._pass_marked = self._pass_marked, False
            if self._snapshots_armed and self.repeatable_passes and not marked:
                self._begin_repeatable_pass()
            capturing = self._capture_pass(count)
            listing = self._native_list(count)
            if not capturing:
                self._chain_pass(count)
            rows = self._step_rows(count)
            start = self.positions[self._slot]
            with self.media_positions(self._slot, start, count) as media:
                history = enter(device, rows)
                if media is not None and self._reads_tokens():
                    self.overlay_media(media, start, count, rows[0], self.streams)
                if tap and self.mtp is not None:
                    self._capture_embeddings(count, rows[0])
                logits = self._forward(count, rows, scores, greedy, tap)
            if self._batched:
                self.weights.end_batch()
            if capturing:
                capturing, self._layer_mark = False, None
                print("captured pass:", self.weights.device._capture_end(True), flush=True)
            if listing:
                self._layer_mark = None
                print(f"native list of {count} rows:\n{self.weights.device._native_end()}", flush=True)
        except BaseException:
            if listing:
                self._layer_mark = None
                self.weights.device._native_end()
            if capturing:
                self._layer_mark = None
                self.weights.device._capture_end(False)
            if self._batched:
                if self.decode_graph or self.verify_graph:
                    device._finish_graph(True)
                self.weights.end_batch(True)
            self._batched = False
            self._slot_list = ()
            raise
        self._batched = False
        return history, logits

    _rows_ahead = None          # (tokens, history) of the rows that the helper thread reads or has read, not taken yet

    def read_ahead(self, ids, slot=0):
        """The helper thread reads the embedding and Engram rows of `ids`; the next verification window takes them if it is `ids` or the front of it."""
        reader = getattr(self.weights.device, "prefetch_token_rows", None)
        if reader is not None:
            ids = tuple(int(t) for t in ids)
            reader(list(ids), list(self._history[slot]))
            self._rows_ahead = (ids, tuple(self._history[slot]))

    def advance(self, token_ids, *, scored_positions=(), slot=0, greedy=False, tap=False):
        """Append one chunk to a sequence slot and return logits for the requested chunk-local positions.

        `greedy` (at most BATCH_LIMIT tokens) returns the best token of every position instead, `tap` keeps the final
        residual streams and the normalized embeddings of the chunk for the MTP draft layer."""
        with self._lock:
            if self.weights is None or self._failed:
                raise RuntimeError("SYCL sequence is closed or requires reset")
            if not 0 <= slot < self.slots:
                raise ValueError("SYCL sequence slot is outside the arena")
            ids = tuple(token_ids)
            scores = tuple(scored_positions)
            if not ids or len(ids) > self.MAX_CHUNK or self.positions[slot] + len(ids) > self.capacity:
                raise ValueError("SYCL chunk exceeds the remaining context capacity")
            if any(not 0 <= pos < len(ids) for pos in scores):
                raise ValueError("SYCL scored position is outside the chunk")
            if tap and self.mtp is None or greedy and not self._decodes(len(ids)):
                raise ValueError("invalid SYCL advance options")
            self._slot, self._slot_list = slot, ()
            if self.stage_prefill is not None and not tap and not greedy:
                native = self.native_rows(slot, ids, self.positions[slot], None, scores)
                if native is not None:
                    return native
            def enter(device, rows):
                args = ([int(t) for t in ids], list(self._history[slot]), rows[0], rows[5], self.streams)
                if self.verify_graph and self._snapshots_armed:
                    return device.token_inputs(*args, True)
                return device.token_inputs(*args)

            if self.verify_graph and self._snapshots_armed:
                # read the window's embedding and Engram rows on a helper thread while this step's launch work runs
                ahead, self._rows_ahead = self._rows_ahead, None
                if ahead is None or (ahead[0][:len(ids)], ahead[1]) != (ids, tuple(self._history[slot])):
                    self.read_ahead(ids, slot)
                    self._rows_ahead = None
            history, logits = self._run(len(ids), enter, scores, greedy, tap)
            self.changes += 1
            self.positions[slot] += len(ids)
            self._history[slot] = tuple(history)
            self._failed = False
            return logits

    # ---- speculative transactions (the shared adapter addresses sequences by slot; MTP serves one) ----

    def verify(self, slot, ids, argmax=False):
        return self.mtp.verify(ids, argmax=argmax), None



class _MtpSession(SpeculationSession):
    """The shared serial session; a greedy request is verified by the device's argmax (no score rows come back)."""
    greedy = False

    def propose(self, pending, count, sampler, given=None):
        self.greedy = bool(getattr(sampler, "can_reuse_argmax", False))
        return super().propose(pending, count, sampler, given)

    def propose_verify(self, pending, count, sampler):
        """One call for a round whose window may be a draft tree. Greedy (DflashEngine.tree_round): the proposal is the path it confirmed. Sampled
        (DflashEngine.scored_round): the proposal is the whole window, and the host draws along it."""
        engine = self.backend.program.mtp
        if not getattr(sampler, "can_reuse_argmax", False):
            if hasattr(engine, "scored_round"):         # what the engine can do in one call, whatever its method
                return self._propose_scored(engine, pending, count, sampler)
            return super().propose_verify(pending, count, sampler)
        if not hasattr(engine, "tree_round") or engine.strategy.tree_refusal:
            return super().propose_verify(pending, count, sampler)
        with self.backend._lock:
            self._open()
            if pending != self.pending or self.proposal is not None or self.verification is not None:
                raise ValueError("invalid proposal lifecycle")
            native = engine.tree_round(int(pending), int(count))
            if native is not None:
                tokens, winners = native
                self.owner.statistics["drafted"] += len(tokens)
                self.greedy = True
                self.proposal = SpeculativeProposal(tuple(tokens), state=self)
                self.verification = SpeculativeVerification(self.proposal, None, state=self, greedy_tokens=tuple(int(token) for token in winners))
                return self.proposal, self.verification
        return super().propose_verify(pending, count, sampler)

    def _propose_scored(self, engine, pending, count, sampler):
        policy = sampler.policy
        penalties = (float(policy.presence_penalty), float(policy.frequency_penalty)) if device_candidates(sampler) else None
        with self.backend._lock:
            self._open()
            if pending != self.pending or self.proposal is not None or self.verification is not None:
                raise ValueError("invalid proposal lifecycle")
            self.greedy = False
            draft, scores = engine.scored_round(int(pending), int(count), penalties)
            self.owner.statistics["drafted"] += len(draft)
            self.proposal = SpeculativeProposal(tuple(draft), state=self, tree=draft.tree)
            self.verification = SpeculativeVerification(self.proposal, scores, state=self)
            return self.proposal, self.verification

    def verify(self, proposal):
        if not self.greedy:
            return super().verify(proposal)
        with self.backend._lock:
            self._open()
            if proposal is not self.proposal or self.verification is not None:
                raise ValueError("invalid verification lifecycle")
            winners, _ = self.backend.program.verify(self.slot, [self.pending, *proposal.tokens], argmax=True)
            self.verification = SpeculativeVerification(proposal, None, state=self,
                                                        greedy_tokens=tuple(int(token) for token in winners))
            return self.verification


class _MtpExecution(SerialSpeculation):
    def admit(self, slot, mode):
        with self.backend._lock:
            if (mode != "default" or slot not in self.backend.resources._live or slot in self._admitted or
                    len(self._admitted) >= self.capacity):
                raise ValueError("invalid speculative state lease")
            self._admitted.add(slot)
            return _MtpSession(self, slot)


def native_prefill(config):
    """Whether prompts run in the native SYCL prefill: a whole model or a stage's layers. SHIFTER_SYCL_PREFILL=0 turns it off."""
    return (os.environ.get("SHIFTER_SYCL_PREFILL", "1") != "0" and
            (not staged(config) or not config["memory"].get("expert_ram_mib")))


def staged(config):
    """Whether this card runs a layer range of a split model."""
    return bool(config.get("stage_first")) or config.get("stage_stop") is not None


def native_prefill_off(config, program):
    """Why no prompt of this model can use the native SYCL prefill, and what to change; "" when they can."""
    weights = program.weights
    if os.environ.get("SHIFTER_SYCL_PREFILL", "1") == "0":
        return "SHIFTER_SYCL_PREFILL=0 is set"
    if staged(config) and weights.expert_bytes:
        return "this GPU runs a layer range with experts in RAM (give the stage fewer layers or more memory.vram_limit_gib)"
    if not lane_formats(weights.reader.banks, weights.reader.config["num_hidden_layers"]):
        return "it does not read this file's expert formats"
    budget = int(weights.device_budget)
    if off := stage_session_off(program, budget) if staged(config) else session_off(budget, program.capacity):
        return off
    if weights.expert_bytes and not weights.expert_store_bytes:
        return "the experts in RAM are not in the block store, the only one it reads (this plan set memory.expert_store to something other than blocks)"
    return ""


def short_of_memory(error):
    """Whether the GPU had no room. The ledger's two refusals (region_ledger.h, region_charge.h) reach Python as plain RuntimeErrors."""
    return isinstance(error, (MemoryError, CapacityError)) or any(words in str(error) for words in ("GPU memory budget", "more GPU memory"))


class SyclExecution(SharedSyclExecution):
    """Bind the sequence slots of a program and the shared CPU tokenizer to the serving contract."""

    def __init__(self, plan, program):
        self.program = program
        self.closed = False
        self.resources = self
        self.capacity = program.slots
        self.candidate_width = CANDIDATES
        self.context_size, self.least_prompt_chunk = plan.configuration["context_size"], plan.configuration.get("least_prompt_chunk", 0)
        self.batch_size = plan.configuration["batch_size"]
        self.vocabulary = program.config["vocab_size"]
        self.device_uuid = plan.configuration["device_uuid"]
        self.device_account = plan.configuration.get("device_account")
        self._shared_arbitration = plan.configuration["memory"].get("arbitration") == "shared"
        self._adapt_rounds = plan.configuration["expert_adapt_rounds"]
        self._lock = RLock()
        self._leased = set()
        self._tokenizer = None
        self.checkpoint_byte_budget = plan.configuration.get("prefix_cache_mib", 256) << 20
        depth = plan.configuration["mtp_depth"]
        if depth and plan.configuration.get("batched_speculation"):
            self.mtp = (self._batched_mtp if program.mtp is not None else self._batched_dflash2)(plan.configuration)
        elif depth:
            self.mtp = _MtpExecution(self, depth, method=getattr(program.mtp, "METHOD", "mtp"), external=program.external_verification(getattr(program.mtp, "METHOD", "mtp"), depth))
        else:
            self.mtp = None
            self.verifier = self._target_verifier()
        if self.mtp is not None:
            self.mtp.checkpoint_support = True
        # D65: a fresh prompt takes the native SYCL prefill of this process, which reads the engine's own memory; every other
        # batch takes the program's own prefill.
        self._native_prefill = None
        self._prompt_paths = {}      # prefill path of whole prompts, or why it was the general one -> prompts
        self._no_native = native_prefill_off(plan.configuration, program)
        if self._no_native:
            logger.log(logging.WARNING if plan.configuration["optimized_prefill"] else logging.INFO,
                       "Prompts use the slower general prefill, not the native SYCL one: %s", self._no_native)
        else:
            from tempfile import TemporaryDirectory

            from shifter.installation.native_components import compiled_module
            from shifter.weights.adapters.ggml_qwen4 import native_inventory

            from .sycl_prefill import InProcessPrefill, configure_runtime
            configure_runtime()
            with TemporaryDirectory() as directory:
                inventory = Path(directory, "inventory.json")
                inventory.write_text(native_inventory(plan.configuration["artifact_path"]), encoding="utf-8")
                self._native_prefill = InProcessPrefill(program, compiled_module("_sycl_intel_prefill"), str(inventory), plan.configuration["device_uuid"])
            if not staged(plan.configuration) and self._native_prefill.full_card and self._native_prefill.direct:
                from .sycl_prefill import StagePrefill
                program.chunk_prefill = StagePrefill(self._native_prefill)
        if staged(plan.configuration):
            if self._native_prefill is not None:        # the stage's steps come through the program, chunk by chunk
                from .sycl_prefill import StagePrefill
                program.stage_prefill, self._native_prefill = StagePrefill(self._native_prefill), None
                if os.environ.get("SHIFTER_SYCL_WARM", "1") != "0":
                    program.stage_prefill.warm()
        elif os.environ.get("SHIFTER_SYCL_WARM", "1") != "0" and (self._native_prefill is not None or (
                program.weights.expert_bytes and native_prefill(plan.configuration) and not depth)):
            self.warm()
        elif native_prefill(plan.configuration) and not program.weights.expert_bytes:
            self.fit_pieces()

    _session_yields = False # a nearly full card: the native session and the general prefill take turns with what is left
    least_prompt_chunk = 0  # a launch that has a shorter context left does not go below this many tokens at a time
    _piece = None           # tokens of a long prompt that the general prefill takes at once, when the card has no room for MAX_CHUNK

    DECODE_BYTES = 384 << 20        # measured with MTP on SQ4_K_XL: 300 MiB after the first replies

    def fit_pieces(self, least=512):
        """Find at start-up how much of a prompt the general prefill can take at once: its scratch grows with the piece, and a card that
        is nearly full has no room for the largest. Two pieces run, as in a long prompt, while DECODE_BYTES are held back for what later
        requests keep: the rows, taps and recorded steps of decoding. A model without room for `least` tokens is refused."""
        taps = self.program.mtp is not None
        if isinstance(self.program.mtp, DflashEngine):
            self.program.enable_taps()
        self._piece, held = self.program.MAX_CHUNK, None
        while True:
            n = min(2 * self._piece, self.context_size - 1)
            ids = ((np.arange(n, dtype=np.int64) * 7919 + 1013) % 90000 + 1000).tolist()
            try:
                held = self.program.weights.device.create_rows(self.DECODE_BYTES // 4)
                self._program_prefill(0, ids, 0, [n - 1], taps)
                self.program.reset()
                break
            except RuntimeError as error:
                if not short_of_memory(error) or self._piece <= least:
                    raise (CapacityError if short_of_memory(error) else RuntimeError)(
                                       f"the GPU cannot run a prompt of {n} tokens with this model and context: {error}. If memory is short, "
                                       "choose a smaller file, context or projector, or allow experts in RAM with memory.vram_limit_gib and "
                                       "memory.ram_limit_gib.") from error
            finally:
                held = None
            self.program.reset()
            self._piece //= 2
        if self._piece < self.program.MAX_CHUNK:
            logger.warning("Prompts run %d tokens at a time instead of %d: the card has no room for more beside this model and context.",
                           self._piece, self.program.MAX_CHUNK)

    def warm(self, sizes=(8192, 64)):
        """D75: the first prompt of a process pays one-time costs (kernel module loads, scratch classes, the first touch of the weights:
        0.8 s on an 8k prompt, 0.7 s on a 41-token one). Two synthetic prompts at start-up take them before the first request; the slot
        is reset afterwards. Without the native session they still size and fill the cache of a model with experts in RAM: a short first
        request would leave a long one no room. A card that is nearly full takes prompts in smaller pieces (`_narrow`). Where the smallest
        do not fit either, the model is refused: the first real request would meet the same error."""
        native = self._native_prefill
        least = native.min_tokens if native is not None else self.context_size
        taps = self.program.mtp is not None
        n = min(max(sizes), self.context_size - 1)
        while True:
            try:
                if isinstance(self.program.mtp, DflashEngine):
                    self.program.enable_taps()
                # A resident model has nothing to give back later: its prompts have to fit beside what decoding will take.
                kept = (self.program.weights.device.create_rows(self.DECODE_BYTES // 4)
                        if native is not None and native.ledger is not None else None)
                for size in sizes:
                    n = min(size, self.context_size - 1)
                    ids = ((np.arange(n, dtype=np.int64) * 7919 + 1013) % 90000 + 1000).astype("<i4")   # plain text tokens
                    if n >= least and native.prefill(ids) is not None:
                        self.program.reset()
                        self.program.keep_token_tables()
                        continue
                    # The session declines a prompt while the card holds too few experts. The general prefill and one token, as a first
                    # request would run them, size the expert cache and fill it.
                    self._program_prefill(0, ids.tolist(), 0, [n - 1], taps)
                    self.program.advance_slots([0], [1000])
                    self.program.reset()
                    self.program.keep_token_tables()
                    if n >= least:
                        if native.prefill(ids) is None:
                            logger.warning("Prompts of %d tokens use the slower general prefill, not the native SYCL one: the native session "
                                           "declined the warm-up (%s). Raise memory.vram_limit_gib if this is experts in RAM (misses).",
                                           n, native.last)
                        self.program.reset()
                if native is not None:
                    native.map_tables()
                if kept is not None:
                    room = native._free()
                    kept = None
                    if room < self.program.PARTIAL_WORKSPACE_BYTES:         # what the native session declines runs beside nothing else
                        self._session_yields = True
                        self.fit_pieces()
                break
            except Exception as error:
                kept = None
                short = short_of_memory(error)
                if short and self._narrow():
                    continue
                held = self.program.weights.statistics()["device_bytes"] >> 20
                # Too little memory is for the launch to answer: it may have a smaller plan.
                raise (CapacityError if short else RuntimeError)(
                                   f"the GPU cannot run a prompt of {n} tokens with this model and context: {error}. {held} MiB of weights "
                                   "and state are on the card. If memory is short, allow experts in RAM with memory.vram_limit_gib and memory.ram_limit_gib, or "
                                   "choose a smaller file, context or projector.") from error

    def _narrow(self):
        """After a start-up prompt that the card had no room for: half the piece of a prompt that runs at once. False when it cannot get smaller."""
        native = self._native_prefill
        if native is None or self.program.weights.expert_bytes or native.max_tokens // 2 < self.least_prompt_chunk or not native.narrow():
            return False
        self._piece = native.max_tokens
        self.program.reset()
        self.program.release_prefill_rows()
        self.program.weights.device.trim_scratch()
        logger.warning("Prompts run %d tokens at a time instead of %d: the card has no room for more beside this model and context.",
                       self._piece, self.program.MAX_CHUNK)
        return True

    NATIVE_LEAST = 32    # the shortest prompt of the native session on a full card
    SHORT_PROMPT = 128   # prompts below this many tokens that the native session does not take run through the decode kernels

    def _program_prefill(self, slot, chunk, frontier, selected, speculative):
        """The program's own prefill of one sequence's batch. A batch may be longer than the program's activation rows (D74: a native
        prefill takes a whole prompt): it runs in pieces of at most MAX_CHUNK tokens, and a piece scores the rows of `selected` it holds."""
        if self._session_yields and len(chunk) > self.program.BATCH_LIMIT:
            native, self._session_yields = self._native_prefill, False
            native.step_aside()
            try:
                return self._program_prefill(slot, chunk, frontier, selected, speculative)
            finally:
                self._session_yields = True
                self.program.release_prefill_rows()
                self.program.weights.device.trim_scratch()
                native._settle()
        tap = speculative and getattr(self.program.mtp, "needs_tap", True)
        limit = self._piece or self.program.MAX_CHUNK
        if ((not speculative or len(chunk) < self.NATIVE_LEAST) and self.program.BATCH_LIMIT < len(chunk) < self.SHORT_PROMPT
                and not self.program.has_media(slot) and not self.program.weights.cpu_expert_layers):
            # Experts in RAM are the exception: each piece would fetch its own, 0.8 s for every 8 tokens of a 52-token prompt at 12 GiB.
            # D74: a short prompt through the prefill kernels pays their fixed cost (106 / 145 / 230 ms for 16 / 32 / 64 tokens); the decode
            # kernels take it in rows of BATCH_LIMIT (16 ms each: the weights are read once per row) and need no more than half of that.
            limit = self.program.BATCH_LIMIT
        scored = []
        for start in range(0, len(chunk), limit):
            piece = chunk[start:start + limit]
            local = [int(row) - start for row in selected if start <= int(row) < start + len(piece)]
            scored.extend(self.program.advance(piece, scored_positions=local, slot=slot, tap=tap))
            if speculative:
                self.program.mtp.extend(piece, frontier + start, *((slot,) if self.capacity > 1 else ()))   # the draft cache follows every processed token (the native prefill extends it itself)
            elif self.speculative_program is not None:
                self.speculative_program.processed(slot, piece, frontier + start)
        return scored

    def _native_scores(self, slot, chunk, frontier, selected, speculative):
        """The last position's scores from the native prefill when this batch is a whole fresh prompt that asks for nothing else and the
        session takes it; None sends the batch down the program's own prefill."""
        native, row, chunks = self._native_prefill, None, self.program.chunk_prefill
        whole = chunks is None or (frontier == 0 and len(chunk) < self.context_size and selected.size == 1 and int(selected[0]) == len(chunk) - 1)
        if not whole:
            # A prompt that goes on behind state the session does not hold (a chat's next turn): it takes the state over at the next block.
            lead = chunks.lead(slot, frontier, len(chunk), selected.tolist())
            if lead is not None:
                if lead:
                    self._program_prefill(slot, chunk[:lead], frontier, selected[:0], speculative)
                    chunk, frontier, selected = chunk[lead:], frontier + lead, selected - lead
                chunks.take_over(slot)
            why = chunks.refusal(slot, chunk, frontier, selected.tolist())
            if not why:
                self.program.cancel_ahead()
                self.program.settle_drafter()
                row = chunks.run(slot, chunk, frontier, None, tuple(selected.tolist()))
                if self.speculative_program is not None:
                    self.speculative_program.processed(slot, chunk, frontier)
        elif native is None:
            why = self._no_native
        elif frontier != 0:
            why = "the batch continues a prompt"
        elif len(chunk) < native.min_tokens:
            why = "the prompt is short"
        elif len(chunk) >= self.context_size or selected.size != 1 or int(selected[0]) != len(chunk) - 1:
            why = "the batch is not a whole prompt"
        else:
            # What the speculative method reads of the prompt it has declared (prompt_features.py); the path does not depend on it.
            if chunks is not None:
                chunks.leave(range(self.capacity))      # the session has one state: another sequence's prompt ends here
            row = native.prefill(np.asarray(chunk, dtype="<i4"), slot=slot)
            if row is not None and self.speculative_program is not None:
                self.speculative_program.processed(slot, chunk, frontier)
            why = "" if row is not None else f"the native session declined it ({native.last.get('fallback')})"
        path = why or NATIVE_PATH
        if why and path not in self._prompt_paths and len(chunk) >= self.SHORT_PROMPT and native is not None:
            logger.info("A batch of %d prompt tokens used the general prefill: %s", len(chunk), why)
        self._prompt_paths[path] = self._prompt_paths.get(path, 0) + 1
        if not whole:
            return row                      # one row of scores, or none: the prompt goes on
        return None if row is None else [row]

    def kernel_paths(self):
        path = f"general: {self._no_native}" if self._no_native else NATIVE_PATH
        prompts = "prompt chunks" if self.program.stage_prefill is not None else "whole prompts"
        paths = {**super().kernel_paths(), prompts: {"prefill": {path: {}}}}
        if self.program.mtp is not None or self.program.verification_rows:
            why = self.program.window_refusal()
            paths["verification passes"] = {"verify": {f"one queue: {why}" if why else "read-ahead": {}}}
        return paths

    @property
    def kernel_backend(self):
        return "sycl"

    def kernel_runs(self):
        """The launches of the engine, and the whole prompts by who took them: the native prefill, or why it did not."""
        stage = self.program.stage_prefill
        return [*super().kernel_runs(), *(
            ("prompt chunks", "prefill", "general" if why else NATIVE_PATH, "", why, count)
            for why, count in (stage.runs.copy().items() if stage is not None else ())), *(
            ("whole prompts", "prefill", NATIVE_PATH if path == NATIVE_PATH else "general", "",
             "" if path == NATIVE_PATH else path, count) for path, count in self._prompt_paths.copy().items()), *(
            ("verification passes", "verify", path, "", why, count) for (path, why), count in self.program.window_runs.copy().items())]

    def memory_statistics(self):
        return {**super().memory_statistics(), "prompt_paths": dict(self._prompt_paths), "submission_turn": self.program._lock.statistics()}

    def reserve(self, count):
        if type(count) is not int or count < 0:
            raise ValueError("SYCL lease count must be a nonnegative integer")
        with self._lock:
            free = [slot for slot in range(self.capacity) if slot not in self._leased]
            if count > len(free):
                return []
            granted = free[:count]
            for slot in granted:
                self.program.reset(slot)
                self._forget_candidates((slot,))
                if self.speculative_program is not None:
                    self.speculative_program.reset_slot(slot)
            self._leased.update(granted)        # last: a reset that failed leased nothing
            return granted

    # ---- prefix reuse ----

    def _follower(self):
        """What keeps the drafter's state of every sequence, or None."""
        return self.speculative_program or self.program.mtp

    def checkpoint_bytes(self, slot):
        with self._lock, self.program._lock:
            return sycl_checkpoint.measured_bytes(self.program, slot)

    def snapshot(self, slot):
        with self._lock, self.program._lock:
            self.program.cancel_ahead()
            self.program.settle_drafter()
            self.program.flush_restores()
            drafter = None if (follower := self._follower()) is None else follower.save(slot)       # first: it may finish the last commit
            try:
                kept = sycl_checkpoint.save(self.program, slot, self.checkpoint_byte_budget)
            except MemoryError:         # of the host: the sequence is as it was, and goes on without a kept state, as on CUDA and HIP
                return None
            return None if kept is None else SequenceCheckpoint.joined(kept, drafter)

    def restore(self, slot, checkpoint):
        with self._lock, self.program._lock:
            sycl_checkpoint.restore(self.program, slot, checkpoint.target)
            checkpoint.resume(self._follower(), slot)

    def capabilities(self, mode):
        if mode != "default":
            raise ValueError("unknown Qwen4 SYCL mode")
        return {"state_format": "qwen4-sycl-int8-protected", "kv_cache_dtype": "int8-protected",
                "capacity": self.capacity, "max_batch_size": self.batch_size, "output_capacity": min(self.batch_size, self.program.MAX_CHUNK),
                "mtp_depth": self.mtp.depth if self.mtp else 0, "vocabulary": self.vocabulary}

    def execute_token(self, batch, *, mode):
        """One token of one leased sequence (the scheduler's single-sequence decode loop): no batch arrays to build or check."""
        with self._lock:
            slot = int(batch.sequence)
            if (mode != "default" or self.program.mtp is not None or slot not in self._leased or
                    self.program.positions[slot] != batch.position or batch.position >= self.context_size or
                    not 0 <= batch.token < self.vocabulary):
                if self.program.mtp is None and mode == "default":
                    raise ValueError("decode token must extend the leased SYCL sequence within context")
                return self.execute_batch(ExecutionBatch(
                    np.asarray([batch.token], np.int32), np.asarray([batch.position], np.int32),
                    np.asarray([slot], np.int32), np.ones(1, np.int8), request_argmax=batch.request_argmax,
                    return_scores=batch.return_scores), mode=mode)
            started = perf_counter()
            wanted = bool(batch.request_argmax and not batch.return_scores)
            values = self.program.advance_slots([slot], [int(batch.token)], greedy=wanted)
            if self.speculative_program is not None:
                self.speculative_program.processed(slot, [int(batch.token)], batch.position)
            if wanted:
                return StepResult(_ROW_ZERO, None, perf_counter() - started, None, greedy_tokens=(int(values[0]),))
            return StepResult(_ROW_ZERO, None, perf_counter() - started, np.stack([values[0]]), greedy_tokens=None)

    def execute_batch(self, batch, *, mode):
        with self._lock:
            tokens, positions, sequences, outputs = (np.asarray(getattr(batch, name)) for name in
                                                      ("tokens", "positions", "sequences", "outputs"))
            count = tokens.size
            if (mode != "default" or not 0 < count <= self.batch_size or
                    any(a.shape != (count,) or a.dtype.kind not in "iub"
                        for a in (tokens, positions, sequences, outputs))):
                raise ValueError("invalid batch for the leased SYCL sequences")
            if batch.token_mask is not None:
                raise NotImplementedError("SYCL execution supplies unfiltered scores")
            if np.any(tokens < 0) or np.any(tokens >= self.vocabulary):
                raise ValueError("SYCL batch token outside the vocabulary")
            groups = []
            for slot in dict.fromkeys(map(int, sequences)):
                at = np.flatnonzero(sequences == slot)
                frontier = self.program.positions[slot] if slot in self._leased else -1
                if (slot not in self._leased or frontier + at.size > self.context_size or
                        not np.array_equal(positions[at], np.arange(frontier, frontier + at.size))):
                    raise ValueError("SYCL batch must extend each leased sequence within context")
                groups.append((slot, at, np.flatnonzero(outputs[at]).astype(np.int32)))
            started = perf_counter()
            rows, parts = [], []
            speculative = self.program.mtp is not None
            if ((not speculative or len(groups) > 1) and
                    all(at.size == 1 for _, at, _ in groups) and any(sel.size for _, _, sel in groups)):
                # Ordinary decode of one or several sequences: one forward pass shares every weight read, and the
                # greedy token is chosen on the device (a single sequence skips the 1 MiB logits read-back and the host argmax).
                wanted = bool(batch.request_argmax and not batch.return_scores)
                values = []
                for first in range(0, len(groups), self.program.step_limit):       # passes of the decode kernels
                    part = groups[first:first + self.program.step_limit]
                    slots, fed = [slot for slot, _, _ in part], [int(tokens[at[0]]) for _, at, _ in part]
                    plan = None if wanted or batch.sampling is None else self._candidate_plan(
                        slots, fed, [batch.sampling[at[0]] for _, at, _ in part])
                    try:
                        values.extend(self.program.advance_slots(slots, fed, greedy=wanted, **({} if plan is None else {"device_sample": plan}),
                                                                 **({"tap": True} if speculative else {})))
                        if speculative:         # the draft caches follow
                            self.program.mtp.follow(slots, fed, [int(positions[at[0]]) for _, at, _ in part])
                    except BaseException:
                        self._forget_candidates(slots)
                        raise
                if self.speculative_program is not None:
                    for slot, at, _ in groups:
                        self.speculative_program.processed(slot, [int(tokens[at[0]])], int(positions[at[0]]))
                for index, (_, at, selected) in enumerate(groups):
                    if selected.size:
                        rows.append(int(at[0]))
                        parts.append(values[index])
                if plan is not None:
                    order = np.argsort(rows, kind="stable")
                    return StepResult(np.asarray(rows, dtype=np.int32)[order], None, perf_counter() - started, [parts[i] for i in order])
                if wanted:
                    order = np.argsort(rows, kind="stable")
                    return StepResult(np.asarray(rows, dtype=np.int32)[order], None, perf_counter() - started, None,
                                      greedy_tokens=tuple(int(parts[i]) for i in order))
            else:
                for slot, at, selected in groups:
                    chunk = tokens[at].tolist()
                    frontier = self.program.positions[slot]
                    scored = self._native_scores(slot, chunk, frontier, selected, speculative)
                    if scored is None:
                        scored = self._program_prefill(slot, chunk, frontier, selected, speculative)
                    for row, value in zip(selected.tolist(), scored):
                        rows.append(int(at[row]))
                        parts.append(value)
            order = np.argsort(rows, kind="stable")
            selected = np.asarray(rows, dtype=np.int32)[order]
            values = np.stack([parts[i] for i in order]) if parts else None
            greedy = None
            if batch.request_argmax and not batch.return_scores and values is not None:
                greedy = tuple(map(int, np.argmax(values, axis=1)))
                values = None
            return StepResult(selected, None, perf_counter() - started, values, greedy_tokens=greedy)

    def close(self):
        self.closed = True
        self._samplers = None
        if self.speculative_program is not None:
            self.speculative_program.close()
            self.speculative_program = None
        getattr(self.program, "report_screened_head", lambda: None)()
        self.program.close()


def free_memory(device_uuid):
    """Bytes free on the card and in RAM for models."""
    from shifter.runtime.devices import discover
    from shifter.runtime.memory_ledger import model_memory

    card = discover(("level_zero",)).resolve(device_uuid)
    return card.free_bytes if card.free_bytes is not None else card.total_bytes - (1 << 30), model_memory()


class Qwen4SyclRecipe:
    id = "shifter/qwen4_moe/sycl"
    architecture = "qwen4_moe"
    runtime_type = "sycl"
    priority = 80
    supports_resource_limits = True
    # What the engine reads of a profile; the rest is refused by name (recipes/resolution.py: check_settings).
    settings = {"scheduling": ("max_sequences", "max_batch_tokens", "prefill_chunk_size", "chunked_prefill", "prompt_lookup"),
                "memory": ("cpu_experts", "expert_store", "expert_ram_mib", "arbitration", "prefix_cache_mib"),
                "recurrent_checkpoints": ("token_ids", "boundaries", "interval_tokens"),
                "memory.backing": ("experts", "kv", "engram")}

    def supports(self, context):
        return (context.artifact.architecture == self.architecture and
                context.artifact.metadata.get("artifact_format") == PROFILE)

    def resolve(self, context):
        if not self.supports(context) or set(context.artifact.modes) != {"default"}:
            raise ValueError("unsupported Qwen4 SYCL artifact")
        require_shapes("SYCL", context.artifact.metadata["config"], KERNEL_SHAPES)
        profile = context.profile
        try:
            device_uuid = UUID(profile.get("device_uuid") or sycl_config.device_uuid()).hex
        except (KeyError, ValueError) as error:
            raise ValueError("Qwen4 SYCL requires a valid device_uuid") from error
        scope = dict(host_kv=True, expert_slots=True)
        memory = MemoryRequest.with_free_memory(profile.get("memory", {}), lambda: free_memory(device_uuid), **scope)
        placement = MemoryRequest.validate(memory, **scope)
        scheduling = profile.get("scheduling", {})
        context_size = requested_context(profile, context.artifact.metadata["config"]["max_position_embeddings"])
        batch_size = scheduling.get("prefill_chunk_size", scheduling.get("max_batch_tokens", "auto"))
        sequences = requested_sequences(profile)
        # D74: the SYCL engine's native prefill takes a whole prompt of one sequence in a single batch (it runs it window by window
        # inside): its batch may be as long as the context. The program's own rows stay at 8,192 tokens (a longer batch runs in pieces).
        whole_prompts = sequences == 1 and os.environ.get("SHIFTER_SYCL_WINDOWS", "1") != "0"
        if batch_size == "auto":
            batch_size = context_size if whole_prompts else min(8192, context_size)
        if (type(batch_size) is not int or not 0 < batch_size <= (max(8192, context_size) if whole_prompts else 8192) or
                type(sequences) is not int or not 0 < sequences <= MAX_SLOTS):
            raise ValueError(f"Qwen4 SYCL takes 1 to {MAX_SLOTS} sequences and 8,192 tokens per batch")
        overrides = profile.get("dev_overrides", {})
        speculation = resolve_speculation(profile, context.artifact.metadata["config"])
        depth, dflash2 = speculation.depth, speculation.method == "dflash2"
        precision = resolve_precision(profile, PRECISION)
        configuration = {"artifact_path": context.artifact.path, "device_uuid": device_uuid,
                         "context_size": context_size, "batch_size": batch_size, "capacity": sequences, "least_prompt_chunk": profile.get("least_prompt_chunk", 0),
                         "expert_adapt_rounds": adapt_rounds(profile), "prefix_cache_mib": memory.get("prefix_cache_mib", 256),
                         "kv_dtype": precision["kv"][0], "precision": precision, "mtp_depth": depth, "batched_speculation": bool(depth and sequences > 1), "prompt_lookup": bool(scheduling.get("prompt_lookup")),
                         "speculative": "dflash2" if dflash2 else "mtp", "dflash2_path": speculation.draft_model,
                         "mtp_draft_head": speculation.head,
                         "mtp_draft_depth": (speculation.adaptive is not False, speculation.depth_costs_ms), "speculation_choice": speculation.record(),
                         "dflash2_tuning": tuning_from(overrides, speculation.tree, speculation.rows), "dflash2_head_rows": overrides.get("dflash2_head_rows"),
                         "screened_head": overrides.get("screened_head", 1),
                         "optimized_prefill": precision["prefill"][0] == "a8",
                         "memory": memory, "cpu_offload": memory.get("cpu_experts", overrides.get("cpu_offload", False)),
                         "cpu_team": cpu_team(profile), "offload": offload_parameters("intel", profile)}
        if (placement.vram_gib and placement.ram_gib and "expert_store" not in memory and native_prefill(configuration) and
                not session_off(device_limit_bytes(placement), context_size)):
            configuration["memory"] = {**memory, "expert_store": "blocks"}   # where the native prefill reads the experts in RAM
        return RecipePlan(self.id, self.runtime_type, self.architecture, context.artifact.modes,
                          configuration, {"device_uuid": "profile" if profile.get("device_uuid") else "environment"}, self)

    def stage_needs(self, context, planes):
        """What the stages of a layer split with this profile hold beside their weights, from the sizes that the program reserves.
        ``planes``: the bytes of each expert plane, layer by layer."""
        from shifter.recipes.placement import StageNeeds

        profile, config = context.profile, context.artifact.metadata["config"]
        slots, size, layers = profile["scheduling"]["max_sequences"], profile["context_size"], range(len(planes))
        in_ram = layers if profile["memory"]["backing"].get("kv") == "ram" else ()
        count = config["num_experts"]
        # It keeps staging slots and one spare slot in every layer, and verifies drafts in parts that fit them.
        kept = expert_staging_slots(slots, SyclProgram.BATCH_LIMIT if profile["scheduling"].get("prompt_lookup") else 0) + 1
        return StageNeeds(
            state=tuple(slots * sequence_slot_bytes(config, size, 2048, owned=(layer,), host_qsa=in_ram) for layer in layers),
            workspace=SyclProgram.PARTIAL_WORKSPACE_BYTES + DRIVER_BYTES["sycl"] + (slots * size * (32 << 10) if size <= 8192 else 0),
            layer_staging=tuple(sum(sizes) // count * kept for sizes in planes),
            # One expert in the RAM pool: every tensor's part starts at a multiple of 256 bytes.
            pool_blocks=tuple(sum(-(-nbytes // count // 256) * 256 for nbytes in sizes) for sizes in planes))

    @staticmethod
    def sycl_memory_backend():
        from .sycl_weights import native_module

        return native_module()

    def prepare(self, plan):
        config = plan.configuration
        program = SyclProgram(config["artifact_path"], config["device_uuid"], capacity=config["context_size"],
                                optimized_prefill=config["optimized_prefill"], slots=config["capacity"],
                                speculative_depth=config["mtp_depth"], speculative=config["speculative"],
                                dflash2_path=config["dflash2_path"] or None, dflash2_tuning=config["dflash2_tuning"],
                                batched_speculation=config.get("batched_speculation", False),
                                draft_head=config.get("mtp_draft_head", "auto"), draft_depth=config.get("mtp_draft_depth", (True, ())), dflash2_head_rows=config.get("dflash2_head_rows"), memory=config["memory"],
                                cpu_offload=config["cpu_offload"], cpu_team=config.get("cpu_team"), offload=config.get("offload"),
                                host_ledger=config.get("host_ledger"),
                                device_ledger=config.get("device_ledger"), stage_stop=config.get("stage_stop"),
                                stage_first=config.get("stage_first", 0),
                                draft_block_bytes=config.get("draft_block_bytes", 0),
                                prompt_lookup=config.get("prompt_lookup", False), screened_head=config.get("screened_head", 1))
        try:
            execution = SyclExecution(plan, program)
        except BaseException:
            program.close()
            raise
        return prepare_execution(execution, plan.modes)


RECIPE = Qwen4SyclRecipe()
