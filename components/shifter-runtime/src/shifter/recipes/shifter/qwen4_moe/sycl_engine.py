"""What the AMD and the Intel engine of this recipe have in common above their native modules.

`sycl_weights.py` and `sycl.py` derive from these classes
and keep only what differs: preparation, memory plan, prefill and the decode paths of their kernels.
"""
from bisect import bisect_right
from contextlib import contextmanager
from dataclasses import replace
import hashlib

import numpy as np

from shifter.configuration import sycl as sycl_config
from shifter.recipes.proposals import measured_width
from shifter.recipes.kernel_report import PHASES, KernelReport, by_device
from shifter.recipes.stages import StagePlacement
from shifter.recipes.types.memory.cache_arbitration import NATIVE, RESIDENT, CacheArbitration, CacheLoans
from shifter.recipes.types.memory.limits import MemoryRequest
from .host_inputs import token_table_bytes
from .sycl_cache_regions import SyclCacheRegions
from .weight_layout import POOL_COUNTERS, SHORT_HEAD, gdn_parameters, projection_view, snapshot_bytes

_TEXT = "model.language_model."
_QSA_FULL_PROJECTION = sycl_config.overrides.full_qsa   # A/B switch: always project the index queries


# The native stores number the regions of project_packed and project_bf16 in this order, from 1; 0 is any other.
REGION_NAMES = ((".self_attn.", "attention"), (".linear_attn.", "recurrent"), ("_head.", "output head"), (".ple.", "Engram"))


class SharedPreparedWeights:
    """Tensor access and dispatch of the uploaded weights. The engine supplies `device` and the tables."""

    INDEX_BESIDE = False      # the extension can overlap the index update of a dense attention step with the attention

    def configure_expert_offloading(self, cost):
        """`cost`: the primary's AssignCalibration (recipes/types/memory/offload.py), the one record the
        native miss assignment decides from."""
        self.device.configure_expert_offloading(cost.stage_us_per_expert, cost.cpu_us_per_route, cost.cpu_lanes, cost.overlap_us)

    def _moe_entry(self, layer, base=None):
        """(router, shared-expert gate, expert count, routed operands, shared operands) of a decode MoE block."""
        key = layer if base is None else base
        cached = self._moe_cache.get(key)
        if cached is None:
            base = f"model.language_model.layers.{layer}.mlp." if base is None else base
            bank = self.reader.banks[base + "experts.gate_up_proj"]
            count = bank["shape"][0]
            if self.reader.config["num_experts_per_tok"] != 8:
                raise ValueError("SYCL decode MoE requires eight selected experts")
            routed = (self._operand(base + "experts.gate_up_proj", expert=0, part=0),
                      self._operand(base + "experts.gate_up_proj", expert=0, part=1),
                      self._operand(base + "experts.down_proj", expert=0))
            shared = tuple(self._operand(base + f"shared_expert.{name}_proj.weight")
                           for name in ("gate", "up", "down"))
            width = bank["shape"][-1]
            router = self._raw_f32(base + "gate.weight", count * width)
            shared_gate = self._raw_f32(base + "shared_expert_gate.weight", width)
            cached = self._moe_cache[key] = (router, shared_gate, count, routed, shared)
        return cached

    def _decode_pack_bytes(self):
        """What the fused decode needs besides the experts: a pack per layer (its scales, codebooks, router rows and
        shared expert) and the buffers all layers share."""
        packs = [self.device.moe_pack_bytes(*self._moe_entry(layer)[2:])
                 for layer in self.owned_layers or range(self.reader.config["num_hidden_layers"])]
        return sum(packs) + (16 << 20)

    _table_charge = None      # RAM of the token tables, if they are kept there

    def _place_token_tables(self, memory, host_ledger, plan):
        """`backing.engram`: whether the token tables get a copy in RAM, charged before the rest is planned, or are read from the file. Returns
        ``plan(held)``: the plan for the rest beside the RAM they hold. "auto" takes RAM as on the other GPUs, where the profile sets no limits or its
        RAM limit holds them beside all that is planned without them."""
        placement = MemoryRequest.from_memory(memory)
        backing, limit = placement.backing.get("engram") or "auto", placement.ram_gib
        if backing == "file" or backing == "auto" and (host_ledger is None or limit is None and placement.limited):
            return plan(0)
        size = token_table_bytes(self.reader)
        if backing == "auto":
            free, alone = host_ledger.limit - host_ledger.used, plan(0)
            if size > (free if limit is None else min(free, limit * (1 << 30))):
                return alone
            charge = host_ledger.allocate(size)
            try:
                beside = plan(size)
            except ValueError:
                beside = None
            if beside != alone:
                charge.free()
                return alone
            self._table_charge = charge
            return beside
        if limit is not None and size > limit * (1 << 30):
            raise ValueError(f"the token tables take {size / (1 << 30):.1f} GiB of RAM and the RAM limit allows {limit}: "
                             "raise it, or leave them in the file with memory.backing.engram: file")
        self._table_charge = True if host_ledger is None else host_ledger.allocate(size)
        return plan(size)

    def _configure_token_inputs(self):
        """Describe the file-backed embedding and Engram rows to the device (packed copies, device decode)."""
        inputs = self.host_inputs
        banks = [(bank.base, bank.scale_base, bank.stride, bank.rows) for bank in (inputs.embedding, *inputs.shards)]
        self.device.configure_token_inputs(
            banks, int(inputs.eos), inputs.order, inputs.heads, inputs.vocab_size, inputs.embedding.width,
            inputs.engram_width, [int(v) for v in inputs.multipliers], [int(v) for v in inputs.offsets],
            [int(v) for v in inputs.sizes])
        if self._table_charge is not None:
            self.device.hold_token_tables()

    def statistics(self):
        if self.device is None:
            raise RuntimeError("SYCL weights are closed")
        stats = {**self.device.statistics(), "host_backed_payload_bytes": self.plan.backing_bytes}
        if self.partial_ready:
            stats.update(zip(POOL_COUNTERS, self.device.partial_layer_statistics()))
        return stats

    # The passes and launches of recipes/kernel_report.py: plain counters of the native store.
    def begin_pass(self, phase):
        begin = getattr(self.device, "begin_pass", None)
        if begin is not None:
            begin(PHASES.index(phase))

    def kernel_runs(self):
        return self.device.kernel_runs() if hasattr(self.device, "kernel_runs") else []

    def kernel_passes(self):
        return self.device.kernel_passes() if hasattr(self.device, "kernel_passes") else {}

    @staticmethod
    def _region(name):
        return next((index for index, (part, _) in enumerate(REGION_NAMES, 1) if part in name), 0)

    def kernel_paths(self):
        """{region: {"prefill" / "decode" / "verify": {kernel path: {weight format: projections}}}}, by the native dispatch's own rules.
        "general" is the path for any format: correct, and much slower than the others."""
        if not hasattr(self.device, "moe_paths"):
            return {}
        report = {}

        def count(region, codec, paths):
            for stage, path in zip(PHASES, paths):
                formats = report.setdefault(region, {}).setdefault(stage, {}).setdefault(path, {})
                formats[codec] = formats.get(codec, 0) + 1

        for name, bank in self.reader.banks.items():
            if bank["residency"] != "device" or (name.startswith("mtp.") and not self.include_mtp) or name == SHORT_HEAD:
                continue
            layer = name.partition(".layers.")[2].partition(".")[0]
            if self.owned_layers is not None and layer and not name.startswith("mtp.") and int(layer) not in self.owned_layers:
                continue
            codec = bank.get("codec") or ""
            if name.endswith(".experts.down_proj"):
                base = name.removesuffix("experts.down_proj")
                gate = base + "experts.gate_up_proj"
                routed = (self._operand(gate, expert=0, part=0), self._operand(gate, expert=0, part=1),
                          self._operand(name, expert=0))
                shared = tuple(self._operand(f"{base}shared_expert.{part}_proj.weight") for part in ("gate", "up", "down"))
                codecs = [self.reader.banks[key]["codec"].partition("-")[0]
                          for key in (gate, name, base + "shared_expert.gate_proj.weight")]
                count("experts", "/".join(codecs), self.device.moe_paths(routed, shared, bank["shape"][0]))
            elif "hyper_connection" in name:
                if name.endswith("input_mix_weight_down.weight"):
                    base = name.removesuffix("input_mix_weight_down.weight")
                    parts = [base + f"{part}.weight" for part in ("input_mix_weight_down", "input_mix_weight_up", "block_inject_weight")]
                    operands = [self._operand(part) if part in self.reader.banks else None for part in parts]
                    count("hyper-connections", codec.partition("-")[0],
                          self.device.hyperconnection_paths(self.reader.config["hc_count"], *operands))
            elif len(bank["shape"]) == 2 and codec.startswith(("SQ", "SIQ", "BF16")) and not any(
                    part in name for part in (".shared_expert.", ".indexer.")):          # part of the experts; has one kernel
                region = next((label for part, label in REGION_NAMES if part in name), "other")
                paths = self.device.dense_paths(self._native_operand(self._view(name, None, None)))
                if region == "output head":
                    paths = (paths[1], *paths[1:])          # a prompt scores one row, like a decode step
                count(region, codec.partition("-")[0], paths)
        return report

    def begin_batch(self):
        """Queue the regions of a decode step in one command buffer. False when unsupported."""
        return bool(self.device.begin_batch())

    def kick(self):
        self.device.kick()

    def end_batch(self, abort=False):
        self.device.end_batch(abort)

    def project_packed(self, name, flattened_input, *, row_offset=0, rows=None, part=None,
                       expert=None, resident_input=None, resident_output=None,
                       resident_row_map=None, row_map_extent=0, row_map_offset=0):
        """Run the direct packed binding on already loaded weights (`resident_row_map`: device rows of uint32 naming the
        physical weight row of each of the `rows` outputs; `row_map_extent` is one past the largest)."""
        if self.device is None:
            raise RuntimeError("SYCL weights are closed")
        view = self._view(name, part, expert)
        if rows is None:
            rows = view.rows - row_offset
        if row_offset < 0 or rows <= 0 or row_offset + rows > view.rows:
            raise ValueError(f"invalid SYCL projection output rows: {name}")
        index = self._tensor_indices
        return self.device.project(index[view.weights], index[view.scales or view.weights],
                                   index[view.signs] if view.signs else -1, flattened_input,
                                   view.columns, view.first_row + row_offset, rows, view.bits,
                                   index[view.book] if view.book else -1,
                                   index[view.second_book] if view.second_book else -1,
                                   [] if resident_row_map is not None else view.row_map[row_offset:row_offset + rows],
                                   resident_input=resident_input, resident_output=resident_output,
                                   resident_row_map=resident_row_map, row_map_extent=row_map_extent,
                                   row_map_offset=row_map_offset, region=self._region(name))

    def project_bf16(self, name, flattened_input, *, resident_input=None, resident_output=None,
                     first_row=0, beside=False):
        """Project a GGUF BF16 bank, preserving logical order across physical slices.
        `first_row` (resident output only) skips the slices that end at or before that logical row; their columns keep
        whatever the output rows already hold. `beside` leaves out the barrier after a resident projection: the index update
        that follows it decides whether the attention region may overlap the work."""
        if self.device is None:
            raise RuntimeError("SYCL weights are closed")
        bank = self.reader.banks[name]
        field = bank["fields"]["weight"]
        if len(bank["shape"]) != 2 or bank["residency"] != "device" or field["dtype"] != "BF16":
            raise ValueError(f"invalid Qwen4 SYCL BF16 projection {name}")
        height, width = bank["shape"]
        stride = width * 2
        sections = []
        written = 0
        for offset, count, segment_stride in field["segments"]:
            position = bisect_right(self._tensor_offsets, offset) - 1
            if position < 0:
                raise ValueError(f"unbound Qwen4 SYCL BF16 projection {name}")
            physical, tensor = self.plan.tensors[position]
            origin = tensor.offset
            if (offset - origin) % stride or count * segment_stride % stride:
                raise ValueError(f"unaligned Qwen4 SYCL BF16 projection {name}")
            rows = count * segment_stride // stride
            if offset + rows * stride > origin + tensor.nbytes:
                raise ValueError(f"out-of-bounds Qwen4 SYCL BF16 projection {name}")
            index = self._tensor_indices[physical]
            if resident_output is not None:
                # Sections are written side by side into rows of the full logical width.
                if written + rows <= first_row:
                    written += rows
                    continue
                self.device.project(index, index, -1, flattened_input,
                                    width, (offset - origin) // stride, rows, 16, resident_input=resident_input,
                                    resident_output=resident_output, output_stride=height,
                                    output_offset=written, region=self._region(name), **({"beside": True} if beside else {}))
                written += rows
                continue
            result = self.device.project(index, index, -1, flattened_input,
                                         width, (offset - origin) // stride, rows, 16, resident_input=resident_input,
                                         region=self._region(name))
            sections.append(np.array(result, dtype=np.float32).reshape(-1, rows))
        if resident_output is not None:
            if written != height:
                raise ValueError(f"incomplete Qwen4 SYCL BF16 projection {name}")
            return None
        if sum(section.shape[1] for section in sections) != height:
            raise ValueError(f"incomplete Qwen4 SYCL BF16 projection {name}")
        return np.concatenate(sections, axis=1)

    def raw_tensor(self, name, length, dtype):
        """The device tensor index of a raw bank (F32 or I32 vector of `length` elements) planned for upload."""
        key = (name, length, dtype)
        bound = self._raw_indices.get(key)
        if bound is not None:
            return bound
        field = self.reader.banks[name]["fields"]["weight"]
        if field["dtype"] != dtype:
            raise ValueError(f"invalid Qwen4 SYCL raw encoding for {name}")
        (offset, count, stride), = field["segments"]
        size = length * 4
        if count * stride == size:
            for physical, tensor in self.plan.tensors:
                if tensor.offset == offset and tensor.nbytes == size:
                    index = self._raw_indices[key] = self._tensor_indices[physical]
                    return index
        raise ValueError(f"unbound Qwen4 SYCL raw tensor {name}")

    def host_vector(self, name, dtype):
        """A raw bank read from the file-backed GGUF as a NumPy vector."""
        field = self.reader.banks[name]["fields"]["weight"]
        (offset, count, stride), = field["segments"]
        return np.frombuffer(self.backing, dtype=dtype, count=count * stride // np.dtype(dtype).itemsize,
                             offset=offset).copy()

    def run_expert(self, layer, expert, flattened_input):
        """Run a single selected routed expert with device-local intermediates."""
        if self.device is None:
            raise RuntimeError("SYCL weights are closed")
        if not 0 <= layer < self.reader.config["num_hidden_layers"]:
            raise ValueError("Qwen4 layer outside the model")
        base = f"model.language_model.layers.{layer}.mlp.experts."
        gate = self._operand(base + "gate_up_proj", part=0, expert=expert)
        up = self._operand(base + "gate_up_proj", part=1, expert=expert)
        down = self._operand(base + "down_proj", expert=expert)
        return self.device.expert(gate, up, down, flattened_input)

    def prefetch_tensors(self, layer):
        """Weight tensor indices of the big projections of `layer` in the order it runs them (the LM head after the last)."""
        if self.device is None:
            return []
        layers = self.reader.config["num_hidden_layers"]
        base = f"model.language_model.layers.{layer}."
        if layer >= layers:
            names = ["lm_head.weight"]
            base = ""
        elif self.reader.config["layer_types"][layer] == "linear_attention":
            names = ["linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "linear_attn.out_proj.weight"]
        else:
            names = ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                     "self_attn.o_proj.weight"]
        return [self._tensor_indices[self._view(base + name, None, None).weights] for name in names]

    def prefetch_operand(self, layer):
        """The first big projection of `layer` (GDN qkv, attention q) or the LM head after the last layer: the weights the
        decode MoE block of the layer before it pulls toward the LLC while it is latency bound (cross-layer prefetch)."""
        if self.device is None:
            return None
        cached = self._prefetch_cache.get(layer, False)
        if cached is False:
            layers = self.reader.config["num_hidden_layers"]
            if layer >= layers:
                name = "lm_head.weight"
            elif self.reader.config["layer_types"][layer] == "linear_attention":
                name = f"model.language_model.layers.{layer}.linear_attn.in_proj_qkv.weight"
            else:
                name = f"model.language_model.layers.{layer}.self_attn.q_proj.weight"
            try:
                # the row map of a GDN projection only reorders rows: the weights occupy the same bytes
                cached = self._native_operand(self._view(name, None, None))
            except (KeyError, ValueError):
                cached = None
            self._prefetch_cache[layer] = cached
        return cached

    def run_gdn(self, layer, inputs, state, parameters, sigmoid_gate, *,
                scan=False, resident_input=None, resident_output=None,
                slots=(), slot=0):
        """Record the five packed projections and the GDN state update together."""
        if self.device is None:
            raise RuntimeError("SYCL weights are closed")
        cached = self._gdn_cache.get(layer)
        if cached is None:
            base = f"model.language_model.layers.{layer}.linear_attn."
            views = [self._view(base + name + ".weight", None, None) for name in
                     ("in_proj_qkv", "in_proj_a", "in_proj_b", "in_proj_z", "out_proj")]
            cached = self._gdn_cache[layer] = [
                [self._native_operand(view) for view in views], [view.row_map for view in views],
                np.ascontiguousarray(np.concatenate((parameters.a_log, parameters.bias)), dtype=np.float32)]
        operands, row_maps, control = cached
        if any(row_maps):
            # The device keeps its own copy of the row maps after the first call.
            cached[1] = [()] * len(row_maps)
        return self.device.gdn_layer(
            state, operands, row_maps,
            inputs, parameters.taps, control,
            parameters.gain, sigmoid_gate, self.reader.config["rms_norm_eps"], scan, list(slots), slot,
            resident_input, resident_output)

    def run_attention(self, layer, inputs, state, norms, rotary, theta, qsa_index, *,
                      resident_input=None, resident_output=None, base=None):
        """Record the packed QKV, prepared attention, and output projection together (`base` names another block)."""
        if self.device is None:
            raise RuntimeError("SYCL weights are closed")
        key = layer if base is None else base
        operands = self._attention_cache.get(key)
        if operands is None:
            prefix = f"model.language_model.layers.{layer}.self_attn." if base is None else base
            operands = self._attention_cache[key] = [
                self._operand(prefix + name + "_proj.weight") for name in ("q", "k", "v", "o")]
        return self.device.attention_layer(state, operands, inputs, *norms, rotary, theta,
                                           self.reader.config["rms_norm_eps"], qsa_index, resident_input, resident_output)

    def run_hyperconnection(self, layer, block, residual, pending=(), previous_gates=(), *,
                            resident=None, resident_pending=None,
                            resident_old_gates=None, resident_hidden=None, resident_gates=None, base=None):
        """Run one attention or MoE hyperconnection with local packed intermediates (`base` names another block)."""
        if self.device is None:
            raise RuntimeError("SYCL weights are closed")
        config = self.reader.config
        if base is None:
            if not 0 <= layer < config["num_hidden_layers"] or block not in ("attn", "mlp"):
                raise ValueError("Qwen4 hyperconnection outside the model")
            base = f"model.language_model.layers.{layer}.{block}_hyper_connection."
        return self._hyperconnection(base, residual, pending, previous_gates, resident,
                                     resident_pending, resident_old_gates, resident_hidden, resident_gates)

    def mix_head(self, residual, pending, previous_gates, *, resident=None,
                 resident_pending=None, resident_old_gates=None, resident_hidden=None,
                 base="model.language_model.hyper_connection_mixer."):
        return self._hyperconnection(base, residual,
                                     pending, previous_gates, resident, resident_pending, resident_old_gates,
                                     resident_hidden)

    def _hyperconnection(self, base, residual, pending, previous_gates, resident, resident_pending, resident_old_gates, resident_hidden=None, resident_gates=None):
        if self.device is None:
            raise RuntimeError("SYCL weights are closed")
        cached = self._hc_cache.get(base)
        if cached is None:
            config = self.reader.config
            down = self._operand(base + "input_mix_weight_down.weight")
            up = self._operand(base + "input_mix_weight_up.weight")
            inject_name = base + "block_inject_weight.weight"
            inject = self._operand(inject_name) if inject_name in self.reader.banks else None
            width = self.reader.banks[base + "input_mix_weight_down.weight"]["shape"][-1]
            gain = self._raw_f32(base + "hc_norm.weight", width, transform="minus_one")
            cached = self._hc_cache[base] = (gain, config["hc_count"], config["rms_norm_eps"], down, up, inject)
        gain, streams, epsilon, down, up, inject = cached
        return self.device.hyperconnection(gain, streams, epsilon, down, up, inject,
                                           residual, pending, previous_gates, resident, resident_pending,
                                           resident_old_gates, resident_hidden, resident_gates)

    def _raw_f32(self, name, length, *, transform=None):
        key = (name, length, transform)
        bound = self._raw_indices.get(key)
        if bound is not None:
            return bound
        field = self.reader.banks[name]["fields"]["weight"]
        if field["dtype"] != "F32" or field.get("transform") != transform:
            raise ValueError(f"invalid Qwen4 SYCL raw encoding for {name}")
        (offset, count, stride), = field["segments"]
        size = length * 4
        if count * stride == size:
            for physical, tensor in self.plan.tensors:
                if tensor.offset == offset and tensor.nbytes == size:
                    index = self._tensor_indices[physical]
                    self._raw_indices[key] = index
                    return index
        raise ValueError(f"unbound Qwen4 SYCL raw tensor {name}")

    def _view(self, name, part, expert):
        key = (name, part, expert)
        view = self._views.get(key)
        if view is None:
            view = projection_view(self.reader, name, part=part, expert=expert)
            self._views[key] = view
        return view

    def _operand(self, name, *, part=None, expert=None):
        view = self._view(name, part, expert)
        if view.row_map:
            raise ValueError(f"unexpected row map in SYCL projection binding for {name}")
        return self._native_operand(view)

    def _canonical_signs(self, name):
        """Index of the sign vector `name`, replaced by the first tensor with identical bytes.

        Projections that read the same activation (GDN qkv/z/a/b, attention q/k/v, shared-expert gate/up) carry
        separate but identical sign tensors; one shared index lets the runtime rotate (and quantize) the input once."""
        index = self._tensor_indices.get(name, -1)
        if index < 0:
            return -1
        cached = self._sign_index.get(index)
        if cached is None:
            tensor = self._tensors_by_name.get(name)
            if tensor is None:
                self._tensors_by_name = dict(self.plan.tensors)
                tensor = self._tensors_by_name[name]
            data = self.backing[tensor.offset:tensor.offset + tensor.nbytes]
            key = (len(data), hashlib.blake2b(data, digest_size=16).digest())
            cached = self._sign_index[index] = self._sign_content.setdefault(key, index)
        return cached

    def close(self):
        self.device = None
        self._table_charge = None
        self.backing.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class SharedSyclProgram:
    """Sequence state and the layer operations that do not depend on the engine."""

    changes = 0             # of any sequence, by the host alone or by a step that began (SharedSyclExecution.work_mark)

    _media = None                   # slot -> (PromptMedia, its positions on the device); set by attach_media

    def _arm_prefetch(self, count):
        scale = self.PREFETCH_WIDTHS.get(count) if self._prefetch is not None else None
        if scale is not None:
            self.weights.device.arm_prefetch(scale * self._prefetch[0])
        self._marking = scale is not None

    def _raw(self, name, dtype):
        field = self.weights.reader.banks[name]["fields"]["weight"]
        if field["dtype"] != ("F16" if dtype == "<f2" else "F32"):
            raise ValueError(f"invalid Qwen4 SYCL raw data for {name}")
        backing = self.weights.backing
        pieces = [np.frombuffer(backing[offset:offset + length * stride], dtype=dtype)
                  for offset, length, stride in field["segments"]]
        return np.concatenate(pieces).astype(np.float32)

    def _project(self, name, data, rows):
        return np.asarray(self.weights.project_packed(name, data),
                          dtype=np.float32).reshape(len(data), rows)

    @property
    def position(self):
        return self.positions[0]

    def _ple_state(self):
        """The Engram state of all slots: one set of weights, one convolution history per slot."""
        ple = self._ple
        if ple is None:
            base = f"{_TEXT}layers.{self.ple_layer}.ple."
            config = self.config
            filters = self._raw(base + "conv1d.weight", "<f2")
            gains = [self._raw(base + n + ".weight", "<f4").tolist()
                     for n in ("norm_key", "norm_query", "norm_conv")]
            ple = self._ple = self.weights.device.create_ple(
                self.width, self.streams, config["ple_conv_kernel_size"],
                config["ngram_size"], self.epsilon, filters, gains, self.slots)
            if self.snapshot_slots:
                ple.enable_snapshots(self.snapshot_slots)
                ple.arm_snapshots(self._snapshots_armed)
        return ple

    def _gdn_entry(self, layer):
        entry = self._gdn_layers.get(layer)
        if entry is None:
            state = self.weights.device.create_gdn(self.qk_heads, self.v_heads,
                                                   self.v_width, 128 ** -0.5, 1e-6, self.slots)
            if self.snapshot_slots:
                state.enable_snapshots(self.snapshot_slots)
                state.arm_snapshots(self._snapshots_armed)
            entry = self._gdn_layers[layer] = (state, gdn_parameters(self.weights.reader, self.weights.backing, layer))
        return entry

    def _gdn(self, layer, x, output):
        state, parameters = self._gdn_entry(layer)
        self.weights.run_gdn(layer, (), state, parameters, self.sigmoid_gdn, resident_input=x, resident_output=output, scan=self.optimized_prefill,
                             slots=self._verify_slots or self._slot_list, slot=self._slot)

    def _attention_state(self, layer, slot):
        entry = self._attn_states.get((layer, slot))
        if entry is None:
            base = f"{_TEXT}layers.{layer}.self_attn."
            layer_states = self._attn_arenas.get(layer)
            if layer_states is None:
                # the caches of all slots of a layer live in one arena, so a decode step attends for every slot at once
                layer_states = self._attn_arenas[layer] = self.weights.device.create_attention_slots(
                    self.config["num_attention_heads"], self.config["num_key_value_heads"],
                    self.capacity, self.slots, layer in self.weights.host_qsa_layers)
            state = layer_states[slot]
            qsa = None
            if self.capacity > self.dense_limit:
                qsa = self.weights.device.create_qsa_index(
                    self.capacity, self.config["indexer_compress_ratio"],
                    self.config["indexer_budget"], self.rotary, self.theta, self.epsilon,
                    self._raw(base + "indexer.q_layernorm.weight", "<f4"),
                    self._raw(base + "indexer.k_layernorm.weight", "<f4"))
                first = next((index for (other, _), (_, index) in self._attn_states.items() if other == layer), None)
                if first is not None:
                    qsa.share_stage(first)      # one prompt chunk runs at a time
            entry = self._attn_states[(layer, slot)] = (state, qsa)
        return entry

    def create_sequence_state(self, first, last):
        """Allocate the state of every slot for layers [first, last) now, so later grants leave room for it."""
        kinds = self.config["layer_types"]
        for layer in range(first, last):
            if kinds[layer] == "full_attention":
                for slot in range(self.slots):
                    self._attention_state(layer, slot)
            else:
                self._gdn_entry(layer)

    def _attention(self, layer, x, output):
        base = f"{_TEXT}layers.{layer}.self_attn."
        norms = self._attn_shared.get(layer)
        if norms is None:
            norms = self._attn_shared[layer] = [self._raw(base + name + "_norm.weight", "<f4")
                                                for name in ("q", "k")]
        index_name = base + "indexer.index_qk_proj.weight"
        if self._slot_list or self._verify_slots:
            # Share projections across equal windows, keeping each causal cache independent.
            slots = self._verify_slots or self._slot_list
            window = self._tokens // len(slots)
            entries = [self._attention_state(layer, slot) for slot in slots]
            if entries[0][1] is not None:
                if self._index_rows is None:
                    self._index_rows = self.weights.device.create_rows(self.MAX_CHUNK * 640)
                # The index queries (rows 0-511 of the projection) only feed the block scoring of a sparse selection; while
                # every sequence still attends densely just the index key (rows 512-639) is needed.
                sparse = _QSA_FULL_PROJECTION or any(self.positions[slot] + window > self.dense_limit for slot in slots)
                self.weights.project_bf16(index_name, (), resident_input=x, resident_output=self._index_rows,
                                          first_row=0 if sparse else 512, beside=self.weights.INDEX_BESIDE and not sparse and self._tokens <= 16)
                # all sequences' selections recorded stage by stage (they run side by side on the device)
                self.weights.device.qsa_advance_resident_slots([qsa for _, qsa in entries], self._index_rows, window)
            self.weights.run_attention_slots(layer, [e[0] for e in entries], norms, self.rotary, self.theta,
                                             [e[1] for e in entries], resident_input=x, resident_output=output)
            return
        state, qsa = self._attention_state(layer, self._slot)
        if qsa is not None:
            if self._batched:
                if self._index_rows is None:
                    self._index_rows = self.weights.device.create_rows(self.MAX_CHUNK * 640)
                sparse = _QSA_FULL_PROJECTION or self.positions[self._slot] + self._tokens > self.dense_limit
                self.weights.project_bf16(index_name, (), resident_input=x, resident_output=self._index_rows,
                                          first_row=0 if sparse else 512, beside=self.weights.INDEX_BESIDE and not sparse and self._tokens <= 16)
                self.weights.device.qsa_advance_resident(qsa, self._index_rows, self._tokens)
            else:
                index = self.weights.project_bf16(index_name, (), resident_input=x)
                qsa.advance_device(index)
        self.weights.run_attention(layer, (), state, norms, self.rotary, self.theta, qsa,
                                   resident_input=x, resident_output=output)

    def _mix(self, layer, block, residual, pending, gates, hidden, has_update):
        self.weights.run_hyperconnection(
            layer, block, (), resident=residual,
            resident_pending=pending if has_update else None,
            resident_old_gates=gates if has_update else None,
            resident_hidden=hidden, resident_gates=gates)

    def _engram_resident(self, residual, ngrams, key_rows, value_rows, count):
        base = f"{_TEXT}layers.{self.ple_layer}.ple."
        for name, rows in (("key", key_rows), ("value", value_rows)):
            self.weights.project_bf16(base + name + "_proj.weight", (), resident_input=ngrams, resident_output=rows)
        ple = self._ple_state()
        if self._verify_slots:
            ple.advance_resident_windows(residual, key_rows, value_rows, count // len(self._verify_slots), list(self._verify_slots))
        elif self._slot_list:
            ple.advance_resident_slots(residual, key_rows, value_rows, list(self._slot_list))
        else:
            ple.advance_resident(residual, key_rows, value_rows, count, 0, self._slot)

    def _mix_head(self, active, pending, gates, mixed, has_update):
        self.weights.mix_head((), (), (), resident=active,
                              resident_pending=pending if has_update else None,
                              resident_old_gates=gates if has_update else None, resident_hidden=mixed)

    def enable_taps(self):
        """Keep the block drafter's input: from now on every step records the HyperConnection read of the tap layers of
        the tap slot into a ring, one row per position (position & 4095). Returns the ring (device rows, bf16)."""
        with self._lock:
            if self._tap_ring is None:
                self._tap_ring = self.weights.device.create_rows_bf16(len(self.TAP_LAYERS) * self.TAP_POSITIONS * 2048)
            return self._tap_ring

    def disable_taps(self):
        with self._lock:
            self._tap_ring = None
            self._tap_rings = {}

    def _capture_embeddings(self, count, residual):
        """The normalized token embeddings of a step (the first draft input)."""
        destination = self._tap_embeddings.get(count)
        if destination is None:
            destination = self._tap_embeddings[count] = self.weights.device.create_rows(count * self.width)
            for stale in [size for size in self._tap_embeddings if size > self.BATCH_LIMIT][:-2]:
                del self._tap_embeddings[stale]
        self.mtp.capture_embeddings(count, residual, destination)
        self.tap_embedding = destination

    def _later_workspace_bytes(self, decode_bytes):
        """Scratch that steps after the first cache grant may still add. The first prompt may have been short: a later one needs
        the rows and scratch of whole chunks, beside what decoding keeps (recorded steps, taps, rows). What is idle already is
        part of the peak that the grant starts from."""
        prompt = self._prompt_workspace_bytes()
        return decode_bytes + (max(0, prompt - self.weights.device.statistics()["scratch_device_bytes"]) if prompt else 0)

    def advance_slots(self, slots, token_ids, *, greedy=False, device_sample=None, tap=False):
        """One token for each of several sequences in a single step; returns one logits row per token, or
        with greedy=True the highest-scoring token of every row (the logits stay on the device). With `device_sample`
        (sycl_sampling.py) it returns each row's `CandidateScores`."""
        with self._lock:
            if self.weights is None or self._failed:
                raise RuntimeError("SYCL sequence is closed or requires reset")
            order = tuple(int(slot) for slot in slots)
            ids = tuple(int(token) for token in token_ids)
            count = len(ids)
            if (not 0 < count <= self.step_limit or len(order) != count or len(set(order)) != count or
                    any(not 0 <= slot < self.slots for slot in order) or
                    any(self.positions[slot] + 1 > self.capacity for slot in order)):
                raise ValueError("invalid SYCL multi-sequence step")
            self.weights.allocate_decode_cache(
                self._later_workspace_bytes(self.DECODE_WORKSPACE_BYTES) + self.slots * self.slot_bytes(self.capacity))
            self._slot_list = order
            with self.sampled(device_sample), self.wide_step(count):
                history, logits = self._run(count, lambda device, rows: device.token_inputs_rows(
                    list(ids), [list(self._history[slot]) for slot in order], rows[0], rows[5],
                    self.streams), tuple(range(count)), greedy, tap)
            if device_sample is not None:
                logits = device_sample.read()
            self._slot_list = ()
            for slot, kept in zip(order, history):
                self.changes += 1
                self.positions[slot] += 1
                self._history[slot] = tuple(kept)
            self._failed = False
            return logits

    def arm_snapshots(self, armed):
        """Record the recurrent state after every prefix of the following steps (one verification round)."""
        with self._lock:
            if armed and self.weights.planned_cache and self.weights.cpu_expert_layers:
                self.weights.allocate_decode_cache(
                    self._later_workspace_bytes(256 << 20) + self.slot_bytes(self.capacity) + snapshot_bytes(self.config, self.snapshot_slots, owned=self.weights.owned_layers, folded_slots=self.slots if self.FOLDS_ROWS else 0))
            self._snapshots_armed = bool(armed) and bool(self.snapshot_slots)
            if states := [state for state, _ in self._gdn_layers.values()]:
                type(states[0]).arm_all(states, self._snapshots_armed)
            if self._ple is not None:
                self._ple.arm_snapshots(self._snapshots_armed)

    def truncate_attention(self, position, slot=0):
        """Rewind the attention caches and sparse indexes of a sequence to `position` tokens."""
        with self._lock:
            for (layer, owner), (state, qsa) in self._attn_states.items():
                if owner == slot:
                    state.set_frontier(position)
                    if qsa is not None:
                        qsa.set_frontier(position)

    def reset(self, slot=None):
        with self._lock:
            self.cancel_ahead()         # the state pool resets a stage without asking its bridge
            if self.mtp is not None:
                self.mtp.reset(*(() if slot is None or self.slots == 1 else (slot,)))
            targets = range(self.slots) if slot is None else (slot,)
            for target in targets:
                if not 0 <= target < self.slots:
                    raise ValueError("SYCL sequence slot is outside the arena")
            self._prelude = [item for item in self._prelude if item[2] not in targets]
            for target in targets:
                self._kept_prefix.pop(target, None)
            if slot is None:
                for state, _ in self._gdn_layers.values():
                    state.reset()
            else:
                for state, _ in self._gdn_layers.values():
                    state.reset_slot(slot)
            for (layer, owner), (state, qsa) in self._attn_states.items():
                if owner in targets:
                    state.reset()
                    if qsa is not None:
                        qsa.reset()
            for owner in targets:
                if self._media:
                    self._media.pop(owner, None)
                if self._ple is not None:
                    self._ple.reset_slot(owner)
                self.changes += 1
                self.positions[owner] = 0
                self._history[owner] = ()
            self._failed = False

    # ---- prompts with images ----

    def attach_media(self, slot, media):
        """The images of the prompt that `slot` is about to read, or None to forget them. Text passes never look at them."""
        with self._lock:
            if self._media is None:
                self._media = {}
            self._media.pop(slot, None)
            if media is not None:
                self._media[slot] = media, self.weights.device.create_rope_axes(np.ascontiguousarray(media.positions, np.int32))

    def has_media(self, slot):
        return bool(self._media) and slot in self._media

    def media_of(self, slot):
        """The PromptMedia of a slot's prompt, or None."""
        return (self._media or {}).get(slot, (None, None))[0]

    @contextmanager
    def media_positions(self, slot, start, count):
        """Passes recorded inside turn their rotary embeddings by the prompt's own (t, h, w) positions, if cells
        [start, start + count) or the index block that `start` continues need it. Yields the PromptMedia then, else None."""
        media, axes = (self._media or {}).get(slot, (None, None))
        block = self.config["indexer_compress_ratio"]
        if media is None or not media.touches(max(0, start - block + 1), start + count):
            yield None
            return
        if self._slot_list or count < 2:
            raise ValueError("a prompt chunk with images needs the prefill path")
        device = self.weights.device
        device.use_rope_axes(axes)
        try:
            yield media
        finally:
            device.use_rope_axes(None)

    def overlay_media(self, media, start, count, rows, streams):
        """Put the image rows of cells [start, start + count) over the token embeddings in `rows` ([count][streams][width])."""
        for offset, values in media.rows_in(start, start + count):
            self.weights.device.overlay_rows(rows, offset, np.ascontiguousarray(values), streams)

    def _reads_tokens(self):
        """Whether the pass being recorded starts from token embeddings, not from the rows of an earlier stage."""
        stage = getattr(self, "_stage", None)
        # The first layer: None or 0 (the Intel engine) where the model starts here.
        return not getattr(self, "_host_stage_first", None) and not (stage is not None and stage[0] > 0)

    def draft(self, slot, pending, count):
        return self.mtp.draft(pending, count)

    def commit(self, slot, count, path=None):
        self.mtp.commit(count, **({"path": path} if path else {}))

    def abort(self, slot):
        if self.mtp is not None:
            self.mtp.abort()

    def close(self):
        with self._lock:
            if self.mtp is not None:
                self.mtp.close()
                self.mtp = None
            self.tap = self.tap_embedding = None
            self._tap_embeddings = {}
            self._tap_ring, self._tap_rings, self._prelude = None, {}, []      # a held error may keep this program alive
            self._media = None
            self._gdn_layers = {}
            self._attn_states = {}
            self._attn_arenas = {}
            self._attn_shared = {}
            self._rows = {}
            self._head_input = None
            self._index_rows = None
            self._logit_rows = None
            self._ple = None
            if self.weights is not None:
                self.weights.close()
                self.weights = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class SharedSyclExecution:
    """The part of the execution contract that only forwards to the program."""

    candidate_width = 0         # best scores of a sampled decode row that the device can choose (`CandidateRequest`)
    _samplers = None            # slot -> `DeviceSampler` of ordinary steps

    def _candidate_plan(self, slots, tokens, requests):
        """The device's part of sampling one ordinary step, or None when the host samples from full scores."""
        if requests is None:
            return None
        from .sycl_sampling import BatchPlan, DeviceSampler
        if self._samplers is None:
            self._samplers = {}
        plans = []
        for slot, token, request in zip(slots, tokens, requests, strict=True):
            sampler = self._samplers.get(slot)
            if sampler is None:
                sampler = self._samplers[slot] = DeviceSampler(self.program)
            plans.append(sampler.plan(request.history[:-1], [token], request.presence, request.frequency))
        return BatchPlan(plans)

    def _forget_candidates(self, slots):
        """These sequences start again, or a step of theirs failed: their token counts are built from scratch."""
        for slot in slots:
            if self._samplers and slot in self._samplers:
                self._samplers[slot].invalidate()

    verifier = None             # without a drafter: verifies tokens from elsewhere, between ordinary steps

    speculative_program = None  # what speculation drives in front of the program, if anything

    def _batched_dflash2(self, config):
        """Several sequences: the shared multi-slot block drafter and batched verification windows."""
        from shifter.recipes.speculation import BatchedSpeculation

        from .sycl_batched_dflash2 import BatchedDflash2Program, SyclDflash2Drafter
        program, depth = self.program, config["mtp_depth"]
        drafter = SyclDflash2Drafter(program, program.slots, depth, config["dflash2_path"],
                                       config.get("dflash2_tuning"), config.get("dflash2_head_rows"))
        self.speculative_program = BatchedDflash2Program(program, drafter)
        return BatchedSpeculation(self, depth, method="dflash2", external=program.external_verification("dflash2", depth))

    def _batched_mtp(self, config):
        """Several sequences: one draft pass a step for all of them, and batched verification windows."""
        from shifter.recipes.speculation import AdaptiveDepthSpeculation

        from .speculative import TRIAL_DEPTHS
        from .sycl_batched_mtp import BatchedMtpProgram
        from .sycl_speculation import ROUND_COSTS
        program, depth = self.program, config["mtp_depth"]
        self.speculative_program = BatchedMtpProgram(program, program.mtp)
        adaptive = config["mtp_draft_depth"][0]
        speculation = AdaptiveDepthSpeculation(self, depth, method="mtp", external=program.external_verification("mtp", depth),
                                               adaptive_depth=adaptive, trial_depths=TRIAL_DEPTHS)
        speculation.width_rule = measured_width(replace(ROUND_COSTS["mtp"], pass_rows=program.group_limit), program.measured, fixed=0 if adaptive else depth)
        return speculation

    def _target_verifier(self):
        external = self.program.external_verification()
        if external is None:
            return None
        from shifter.recipes.speculation import BatchedSpeculation

        from .windows import VerifiedWindows
        self.speculative_program = VerifiedWindows(self.program)
        return BatchedSpeculation(self, 0, method="lookup", external=external)

    @property
    def _live(self):
        return self._leased

    def drafter_record(self):
        engine = getattr(self.speculative_program, "drafter", None) or self.program.mtp
        if hasattr(engine, "described"):
            return {**engine.described(), "api": self.kernel_backend}
        if getattr(engine, "record", None):
            return {"api": self.kernel_backend, **engine.record}
        if getattr(engine, "drafter", None) is not None:
            return {**engine.drafter.record, "api": self.kernel_backend}
        return {"api": self.kernel_backend}

    kernel_backend = "sycl"

    def speculative_statistics(self):
        return dict(self.mtp.statistics) if self.mtp else None

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from shifter.processing.qwen4 import load_tokenizer
            self._tokenizer = load_tokenizer(self.program.weights.path)
        return self._tokenizer

    def tokenize(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def detokenize(self, ids):
        return self.tokenizer.decode(list(ids), skip_special_tokens=False)

    def encode_chat(self, messages, options):
        return self.tokenizer.encode_chat(messages, options)

    def is_eos(self, token):
        return int(token) in self.tokenizer.end_ids

    def attach_media(self, slot, media):
        if slot not in self._leased:
            raise ValueError("invalid SYCL sequence lease")
        self.program.attach_media(slot, media)

    def release(self, slots):
        with self._lock:
            slots = tuple(slots)
            if len(set(slots)) != len(slots) or any(slot not in self._leased for slot in slots):
                raise ValueError("invalid SYCL sequence lease")
            self._leased.difference_update(slots)

    def frontiers(self):
        with self._lock:
            return [self.program.positions[slot] if slot in self._leased else 0 for slot in range(self.capacity)]

    def statistics(self):
        with self._lock:
            return {"capacity": self.capacity, "leased": len(self._leased)}

    def resolved_placements(self):
        layers = sorted(self.program.weights.cpu_expert_layers)
        experts = {"backing": "mixed", "host_layers": layers} if layers else {"backing": "device"}
        layers = sorted(self.program.weights.host_qsa_layers)
        attention = {"backing": "mixed", "host_layers": layers} if layers else {"backing": "device"}
        return {"trunk experts": experts, "attention KV": attention, "Engram": {"backing": "file"},
                "token embedding": {"backing": "file"}}

    def kernel_paths(self):
        return self.program.weights.kernel_paths()

    def kernel_runs(self):
        return self.program.weights.kernel_runs()

    def kernel_passes(self):
        return self.program.weights.kernel_passes()

    def device_name(self):
        return self.program.weights.device.statistics().get("device", "")

    def kernel_report(self):
        if self._kernel_report is None:
            self._kernel_report = KernelReport(self, StagePlacement(
                "sycl", self.device_uuid, 0, len(self.program.config["layer_types"]), 0, 0))
        return by_device([self._kernel_report])

    _kernel_report = None

    @property
    def screened_head_state(self):
        """What decided whether greedy verification screens the output head (target_head.py)."""
        return getattr(self.program, "screened_head_state", None)

    def memory_statistics(self):
        stats = self.program.weights.statistics()
        stats = {**stats, "resident_weights_bytes": stats.get("device_bytes", 0)}       # the name the served report reads
        if not stats.get("device_buffer_live_bytes") and (ledger := getattr(self.program.weights, "device_ledger", None)) is not None:
            # A full card has no budget of its own: the card's ledger counts what this model, its drafter and its prompts hold.
            self._ledger_peak = max(self._ledger_peak, ledger.used, getattr(ledger, "peak", 0))
            stats.update(device_buffer_limit_bytes=ledger.limit, device_buffer_live_bytes=ledger.used, device_buffer_peak_bytes=self._ledger_peak)
        if total := self.program.weights.expert_bytes:         # not resident as a whole
            stats.update(expert_total_bytes=total, expert_device_bytes=min(total, stats.get("expert_cache_device_bytes", 0)))
        return stats if self._arbitration is None else {**stats, "arbitration": self._arbitration.record()}

    _arbitration = device_account = None
    _ledger_peak = 0        # the most that a report has seen

    def loan_caches(self):
        """[(device UUID, borrower or None, why not)] for memory that something else on the card leaves unused."""
        weights = self.program.weights
        reason = RESIDENT if not weights.expert_bytes else "" if self._shared_arbitration else NATIVE
        return [(self.device_uuid, None if reason else CacheLoans(self._arbiter, self._between_steps), reason)]

    def _arbiter(self):
        """The arbiter over the caches, once the first decode step has planned them."""
        weights = self.program.weights
        if self._arbitration is None and weights.decode_cache_allocated:
            regions = SyclCacheRegions(weights, self.program.slots)
            self._arbitration = CacheArbitration(regions, regions.envelope, self._adapt_rounds, regions.extend, self.device_account)
        return self._arbitration

    @contextmanager
    def _between_steps(self):
        with self._lock:
            self.program.cancel_ahead()
            if self.program.weights.begin_batch():
                self.program.weights.end_batch()    # a rollback that the last round left recorded has to run
            yield

    def work_mark(self):
        """Grows with every submission to the card, and with every change of a sequence that needs none (`SharedSyclProgram.changes`)."""
        return self.program.weights.device.submission_count() + self.program.changes

    def reclaim_memory(self):
        """Idle scratch, and what the native prefill keeps between prompts."""
        device = self.program.weights.device
        free = device.region_room("workspace")
        native = getattr(self, "_native_prefill", None)
        if native is not None:
            native.step_aside()
        self.program.release_prefill_rows()
        device.trim_scratch()
        return device.region_room("workspace") > free
