"""Prepare device-local Qwen4 GGUF payloads for the SYCL recipe."""

from bisect import bisect_right
import hashlib
import mmap
import os
from pathlib import Path
from uuid import UUID

import numpy as np

from shifter.installation.native_components import compiled_module
from shifter.recipes.shifter.qwen4_moe.weight_layout import (
    POOL_COUNTERS, GdnParameters, ProjectionView, WeightPlan, gdn_parameters, plan_offload, plan_weights,
    expert_staging_slots, projection_view,
)
from shifter.weights.adapters.ggml_qwen4 import reader_for
from shifter.recipes.shifter.qwen4_moe.sycl_engine import SharedPreparedWeights
from shifter.recipes.shifter.qwen4_moe.host_inputs import HostInputs
from shifter.recipes.types.memory.planner import CapacityError
from shifter.recipes.types.memory.offload import (
    configure_expert_store, configure_residency,
)


def native_module():
    """The native module of the Intel cards."""
    # The budget probe can be the first Level Zero client, before prefill or model loading.
    from .sycl_prefill import configure_runtime

    configure_runtime()
    return compiled_module("_sycl_intel")


_LANE_GATE_UP = {"SIQ3.00", "SIQ3.50", "SIQ4.25", "SQ4", "SQ5", "SQ6", "SQ8"}
_LANE_DOWN = _LANE_GATE_UP - {"SIQ3.00"}
_LANE_SHARED = {"SQ4", "SQ5", "SQ6", "SQ8", "SQ9", "BF16"}


def lane_formats(banks, layers):
    """Whether every layer's experts have formats of the lane layout, whose kernels serve the native prefill and the fused decode
    (moe_lane_formats in types/sycl/intel/engine/weights.cpp). Other files keep row-major banks and take the program's own prefill."""
    def codec(name):
        return banks.get(name, {}).get("codec", "").partition("-")[0] or None

    for layer in range(layers):
        base = f"model.language_model.layers.{layer}.mlp."
        gate_up = codec(base + "experts.gate_up_proj")
        if gate_up is None:
            continue
        shared = {codec(base + f"shared_expert.{part}_proj.weight") or "BF16" for part in ("gate", "up", "down")}      # plain rows are no bank
        if (gate_up not in _LANE_GATE_UP or codec(base + "experts.down_proj") not in _LANE_DOWN or
                len(shared) != 1 or not shared <= _LANE_SHARED or
                (gate_up in ("SIQ3.50", "SIQ4.25") and shared != {"SQ8"})):
            return False
    return True


def compact_mixers(banks):
    """Whether every HyperConnection has SQ8 rows: only their INT8 kernels read a residual kept as bf16 in the program's own prefill."""
    codecs = {bank.get("codec") for name, bank in banks.items() if "hyper_connection" in name and not name.startswith("mtp.") and
              name.endswith(("_down.weight", "_up.weight", "inject_weight.weight"))}
    return codecs == {"SQ8"}      # BF16 mixers have no bank


def card_memory(device_uuid):
    from shifter.runtime.devices import discover

    return discover(("level_zero",)).resolve(device_uuid).total_bytes


class PreparedWeights(SharedPreparedWeights):
    """Own the validated directory, file-backed host data and SYCL buffers."""


    def __init__(self, path, device_uuid, *, verify=False, include_mtp=False,
                 memory=None, working_bytes=0, drafter_bytes=None, cpu_offload=False, slots=1, host_ledger=None, device_ledger=None, stage_stop=None, stage_first=0,
                 only=None, capacity=0):
        native = native_module()

        self.path = Path(path).resolve(strict=True)
        self.reader = reader_for(self.path)
        self.plan = plan_weights(self.reader, include_mtp, only)      # `only`: these banks alone (a drafter needs the output head)
        self.include_mtp = include_mtp
        self._tensor_offsets = tuple(tensor.offset for _, tensor in self.plan.tensors)
        self._views = {}
        self._sign_index = {}
        self._sign_content = {}
        self._tensors_by_name = {}
        self._raw_indices = {}
        self._hc_cache = {}
        self._moe_cache = {}
        self._prefetch_cache = {}
        self._gdn_cache = {}
        self._attention_cache = {}
        self.lane_store = False
        self.lane_slots = False
        extents = [(tensor.offset, tensor.nbytes) for _, tensor in self.plan.tensors]
        self._extents = extents
        self.offload_parameters = None       # set by the program before the decode cache is granted
        self._tensor_indices = {name: index for index, (name, _) in enumerate(self.plan.tensors)}
        owned = None
        if stage_first or stage_stop is not None:
            owned = frozenset(range(stage_first, stage_stop or self.reader.config["num_hidden_layers"]))
        self.owned_layers = owned       # None: all of the model's
        skipped = self.plan.unowned_indices(owned, (self.reader.config["num_hidden_layers"],) if include_mtp else ())
        if callable(working_bytes):
            working_bytes = working_bytes(self.reader.config)
        offload = self._place_token_tables(memory, host_ledger, lambda held: plan_offload(
            self.reader, extents, self._tensor_indices, memory, working_bytes, slots, capacity=capacity, host_ledger=host_ledger,
            stream_qsa=(memory or {}).get("backing", {}).get("kv") == "ram", device_ledger=device_ledger, owned=owned, skipped=skipped, held_bytes=held))
        if working_bytes and owned is None and not offload.expert_bytes and not offload.qsa_layers:        # before the weights are read
            held = working_bytes + (drafter_bytes(self.reader.config) if drafter_bytes else 0) + sum(nbytes for index, (_, nbytes) in enumerate(extents) if index not in skipped)
            if (room := offload.device_bytes or card_memory(device_uuid)) and held > room:
                raise CapacityError(f"the weights, per-sequence state and scratch need {held >> 20} MiB of device memory. The budget is {room >> 20} MiB", needed=held, available=room)
        self.planned_cache = offload.planned_cache
        self.device_budget = offload.device_bytes
        self.device_ledger = device_ledger      # of the card, shared by all that allocates on it
        self.cpu_expert_layers = offload.expert_layers
        self.expert_bytes = offload.expert_bytes
        self.expert_store_bytes = offload.store_bytes
        self._expert_banks = offload.banks
        self.host_qsa_layers = offload.qsa_layers     # attention layers whose KV history stays in RAM
        self.decode_cache_allocated = False
        self.strict_partial = "expert_ram_mib" in (memory or {})
        self.partial_ready = False
        self.expert_staging_slots = expert_staging_slots(slots)
        host_indices = {i for planes in self._expert_banks for i in planes}
        unplaced = (set(host_indices) if self.expert_store_bytes else set()) | skipped
        with self.path.open("rb") as source:
            self.backing = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            # The separate SYCL uploader streams device weights. This map
            # primarily supplies sparse embedding and Engram rows.
            if hasattr(self.backing, "madvise") and hasattr(mmap, "MADV_RANDOM"):
                self.backing.madvise(mmap.MADV_RANDOM)
            ledgers = {}
            if host_ledger is not None:
                ledgers["host_ledger"] = host_ledger
            if device_ledger is not None:
                ledgers["device_ledger"] = device_ledger
            self.device = native.WeightStore(str(self.path), extents, UUID(device_uuid).hex, verify,
                                              host_indices, self.device_budget, unplaced, **ledgers)
            # D67: on the full card of the SYCL engine the routed experts live ONCE, in the lane layout the native prefill GEMM reads
            # and the decode kernels follow (SHIFTER_SYCL_LANES=0 keeps the row-major banks and the per-prompt repack)
            lanes = (os.environ.get("SHIFTER_SYCL_LANES", "1") != "0" and
                     lane_formats(self.reader.banks, self.reader.config["num_hidden_layers"]))
            capped = bool(self.expert_bytes)     # a limit that holds every expert leaves the banks whole: they are converted like a full card's
            self.lane_store = lanes and not capped and only is None
            # D72: under a cap the slot banks are lane banks too (every writer converts what it copies in, the stage kernels write lanes);
            # SHIFTER_SYCL_LANE_SLOTS=0 keeps the row-major slots (and the native prefill session of D53 with its per-prompt repack)
            self.lane_slots = lanes and capped and os.environ.get("SHIFTER_SYCL_LANE_SLOTS", "1") != "0"
            if self.lane_store or self.lane_slots:
                self.device.enable_lane_store(True)
            if self.expert_store_bytes:
                configure_expert_store(self.device, self._expert_banks, self.reader.config["num_experts"],
                                       self.expert_store_bytes)
                if (memory or {}).get("expert_store") == "blocks":      # a full copy: read it now, not during the first prompt
                    self.device.preload_expert_store()
            if self.planned_cache:
                self.device.configure_expert_cache(0, True)
                self.device.enable_cpu_offload(cpu_offload, False)
            self.bindings = dict(zip((name for name, _ in self.plan.tensors),
                                     self.device.bindings(), strict=True))
            self.host_inputs = HostInputs(self.reader, self.backing)
            self._configure_token_inputs()
        except BaseException:
            self.close()
            raise

    def allocate_decode_cache(self, reserve_bytes):
        """Grant the remaining buffer budget after preparation and prefill."""
        if not self.expert_bytes or self.decode_cache_allocated:
            return
        self.device.prepare_cpu_expert_activations()
        stats = self.device.statistics()
        reserve_bytes += self._decode_pack_bytes()
        # D52: an in-process SYCL prefill session (sycl_prefill.InProcessPrefill) needs this much for the next prompt. The SYCL
        # prefill scratch it replaces (given back before the session starts) is in the buffer peak already when a SYCL prefill
        # has run: only the difference is reserved.
        # The SYCL prefill's own activation rows are given back before the session starts too (release_prefill_rows).
        external = getattr(self, "external_prefill_bytes", 0)
        if external:
            rows = getattr(self, "prefill_rows_bytes", None)
            reserve_bytes += max(0, external - stats["scratch_device_bytes"] - (rows() if rows else 0))
        room = self.device_budget - stats["device_buffer_peak_bytes"] - reserve_bytes
        experts = self.reader.config["num_experts"]
        quota = min(experts, room * experts // self.expert_bytes)
        if quota <= self.expert_staging_slots:
            raise ValueError("insufficient expert cache space after prefill")
        parameters = self.offload_parameters
        if self.expert_store_bytes and parameters is None:
            raise ValueError("a RAM-limited expert store needs the residency policy")
        self.cache_grants = {"experts": room, "history": 0}
        if parameters is not None:
            self.device.configure_expert_cache(0, True, 0, self.expert_staging_slots)
            configure_residency(self.device, self._expert_banks, self._extents, experts, room,
                                self.expert_staging_slots, parameters)
        else:
            self.device.configure_expert_cache(quota, True, 0, self.expert_staging_slots)
        self.decode_cache_allocated = True

    def prepare_partial(self, reserve_bytes):
        """Bounded expert RAM: put every expert in VRAM or RAM before the first request, so no request reads the model file."""
        self.allocate_decode_cache(reserve_bytes)
        # The store keeps its layers in ascending order (plan_offload); the native side checks each one.
        self.device.prepare_partial_layer([self._moe_entry(layer)[3] for layer in sorted(self.cpu_expert_layers)])
        self.partial_ready = True

    def convert_lane_layers(self):
        """D67: convert every layer's routed expert banks to the lane layout now (the native prefill session reads them directly);
        returns whether all layers are lane layers."""
        if not self.lane_store:
            return False
        for layer in range(self.reader.config["num_hidden_layers"]) if self.owned_layers is None else sorted(self.owned_layers):
            if f"model.language_model.layers.{layer}.mlp.experts.gate_up_proj" not in self.reader.banks:
                continue
            _, _, count, routed, _ = self._moe_entry(layer)
            if not self.device.convert_lane_layer(count, routed):
                raise RuntimeError(f"layer {layer}: the routed experts cannot be kept in the lane layout")
        return True

    def run_moe_decode(self, layer, flattened_input, *, resident_input=None, resident_output=None, a8=False, base=None, prefetch=None,
                       offload_decode=False):
        """Evaluate resident experts with A16 activations and device-local routing and join (`base` names another block,
        e.g. the MTP layer)."""
        if self.device is None:
            raise RuntimeError("SYCL weights are closed")
        if base is None and not 0 <= layer < self.reader.config["num_hidden_layers"]:
            raise ValueError("Qwen4 layer outside the model")
        key = layer if base is None else base
        router, shared_gate, count, routed, shared = self._moe_entry(layer, base)
        return self.device.moe_decode(router, shared_gate, count, routed, shared, flattened_input,
                                      resident_input, resident_output, a8, prefetch,
                                      offload_decode and key in self.cpu_expert_layers)

    def run_attention_slots(self, layer, states, norms, rotary, theta, qsa_indexes, *,
                            resident_input=None, resident_output=None, base=None):
        """Equal windows of several sequences: shared projections, per-sequence caches (`base` names another block)."""
        if self.device is None:
            raise RuntimeError("SYCL weights are closed")
        key = layer if base is None else base
        operands = self._attention_cache.get(key)
        if operands is None:
            base = base or f"model.language_model.layers.{layer}.self_attn."
            operands = self._attention_cache[key] = [
                self._operand(base + name + "_proj.weight") for name in ("q", "k", "v", "o")]
        return self.device.attention_layer_slots(
            states, operands, *norms, rotary, theta,
            self.reader.config["rms_norm_eps"], qsa_indexes, resident_input, resident_output)

    def _native_operand(self, view):
        native = native_module()

        index = self._tensor_indices
        return native.PackedOperand(index[view.weights], index[view.scales or view.weights], self._canonical_signs(view.signs),
                                    view.columns, view.first_row, view.rows, view.bits,
                                    index.get(view.book, -1), index.get(view.second_book, -1))

