"""Qwen4 packed-weight declarations shared by the SYCL engine."""

from bisect import bisect_right
from dataclasses import dataclass
import re

import numpy as np

from shifter.recipes.types.memory.expert_plan import plan_experts
from shifter.recipes.types.memory.limits import MemoryRequest
from shifter.recipes.types.memory.offload import POOL_COUNTERS
from shifter.recipes.types.native_runtime import DRIVER_BYTES
from shifter.weights.gguf import Tensor

from .staged.expert_parameters import expert_planes


@dataclass(frozen=True)
class WeightPlan:
    tensors: tuple[tuple[str, Tensor], ...]
    backing_bytes: int

    def unowned_indices(self, owned_layers, also=()):
        """Leave other stages' blocks unplaced while retaining shared tensors, and the blocks of ``also``."""
        if owned_layers is None:
            return frozenset()
        owned_layers = {*owned_layers, *also}
        return frozenset(index for index, (name, _) in enumerate(self.tensors)
                         if (block := re.match(r"blk\.(\d+)\.", name)) and int(block[1]) not in owned_layers)


@dataclass(frozen=True)
class ProjectionView:
    weights: str
    scales: str | None          # None: BF16 rows, stored as they are
    signs: str | None
    book: str | None
    second_book: str | None
    columns: int
    rows: int
    bits: int
    first_row: int
    row_map: tuple[int, ...] = ()


@dataclass(frozen=True)
class GdnParameters:
    taps: np.ndarray
    a_log: np.ndarray
    bias: np.ndarray
    gain: np.ndarray


SHORT_HEAD = "mtp.proposal_head.weight"      # a second copy of frequent output-head rows; the draft head reads the first (draft_head.py)


def gdn_parameters(reader, backing, layer):
    """Resolve the small GDN operands in logical order from the GGUF."""
    config = reader.config
    if not 0 <= layer < config["num_hidden_layers"] or config["layer_types"][layer] != "linear_attention":
        raise ValueError("requested layer does not have GDN parameters")
    base = f"model.language_model.layers.{layer}.linear_attn."

    def read(name, shape, *, transform=None):
        field = reader.banks[base + name]["fields"]["weight"]
        if field["dtype"] != "F32" or field.get("transform") != transform:
            raise ValueError(f"unexpected layout for {base + name}")
        chunks = [np.frombuffer(backing[offset:offset + length * stride], dtype="<f4")
                  for offset, length, stride in field["segments"]]
        return np.concatenate(chunks).reshape(shape)

    value_heads = config["linear_num_value_heads"]
    value_width = config["linear_value_head_dim"]
    channels = 2 * config["linear_num_key_heads"] * config["linear_key_head_dim"] + value_heads * value_width
    taps = read("conv1d.weight", (channels, config["linear_conv_kernel_dim"])).T.copy()
    negative_decay = read("A_log", (value_heads,), transform="negative_log")
    if not np.all(negative_decay < 0):
        raise ValueError("Qwen4 GDN decay must be negative in the GGUF")
    return GdnParameters(taps, np.log(-negative_decay), read("dt_bias", (value_heads,)),
                         read("norm.weight", (value_width,)))


_SQ_BITS = {"SQ4-G4A1S1": 4, "SQ5-G4A1S1": 5, "SQ6-G4A1S1": 6, "SQ8": 8, "SQ9": 9}
_SIQ_FIELDS = {"SIQ3.00": 12, "SIQ3.50": 14, "SIQ4.25": 17}


def projection_view(reader, name, *, part=None, expert=None):
    """Resolve a physical packed projection or one expert bank part."""
    bank = reader.banks[name]
    codec = bank.get("codec")
    bits = _SQ_BITS.get(codec) or _SIQ_FIELDS.get(codec)
    if codec == "BF16" and bank["residency"] == "device" and len(bank["shape"]) == 2 and part is None and expert is None:
        segments = bank["fields"]["weight"]["segments"]
        rows, columns = bank["shape"]
        names = [key for key, tensor in reader.tensors.items() if tensor.offset == segments[0][0]]
        if len(segments) == 1 and len(names) == 1 and reader.tensors[names[0]].nbytes == rows * columns * 2:
            return ProjectionView(names[0], None, None, None, None, columns, rows, 16, 0)
    if not bits or bank["residency"] != "device":
        raise ValueError(f"unsupported direct SYCL projection: {name}")
    by_offset = {tensor.offset: key for key, tensor in reader.tensors.items()}
    weight_field = "fields" if codec in _SIQ_FIELDS else "q"
    pieces = len(bank["fields"][weight_field]["segments"])
    part_index = 0 if part is None else part
    if not 0 <= part_index < pieces:
        raise ValueError(f"SYCL projection requires an explicit physical part: {name}")

    def tensor(field, segment=0):
        offset, rows, stride = bank["fields"][field]["segments"][segment]
        key = by_offset.get(offset)
        if key is None or reader.tensors[key].nbytes != rows * stride:
            raise ValueError(f"{field} requires a segmented SYCL binding: {name}")
        return key, rows

    def optional(field):
        return tensor(field)[0] if field in bank["fields"] else None

    columns = bank["shape"][-1]
    row_map = ()
    if pieces != 1 and part is None:
        offsets = sorted(by_offset)

        def aliased_rows(field):
            keys = set()
            order = []
            for offset, length, stride in bank["fields"][field]["segments"]:
                position = bisect_right(offsets, offset) - 1
                if position < 0:
                    raise ValueError(f"invalid segmented SYCL projection: {name}")
                origin = offsets[position]
                key = by_offset[origin]
                if (offset - origin) % stride or offset + length * stride > origin + reader.tensors[key].nbytes:
                    raise ValueError(f"invalid segmented SYCL projection: {name}")
                first = (offset - origin) // stride
                keys.add(key)
                order.extend(range(first, first + length))
            if len(keys) != 1:
                raise ValueError(f"SYCL projection requires an explicit physical part: {name}")
            return keys.pop(), tuple(order)

        weights, row_map = aliased_rows(weight_field)
        scales, scale_map = aliased_rows("co")
        if row_map != scale_map:
            raise ValueError(f"SYCL projection scale and weight order differ: {name}")
        rows = scale_rows = len(row_map)
    else:
        weights, rows = tensor(weight_field, part_index)
        scales, scale_rows = tensor("co", part_index)
    if rows != scale_rows:
        raise ValueError(f"SYCL projection scale and weight rows differ: {name}")
    first_row = 0
    if len(bank["shape"]) == 3:
        experts = bank["shape"][0]
        if expert is None or not 0 <= expert < experts or rows % experts:
            raise ValueError(f"SYCL projection requires a valid expert ID: {name}")
        rows //= experts
        first_row = expert * rows
    elif len(bank["shape"]) != 2 or expert is not None or rows != bank["shape"][-2]:
        raise ValueError(f"unsupported direct SYCL projection shape: {name}")

    return ProjectionView(weights, scales, optional("signs"), optional("book"), optional("book1"),
                          columns, rows, bits, first_row, row_map)


def plan_weights(reader, include_mtp=False, only=None):
    """Resolve physical tensor ownership for the ordinary Qwen4 forward pass.

    Several logical banks can refer to the same packed GGUF tensor. Upload each
    device tensor once, preserving its on-disk encoding and companion planes.
    Host payloads and (unless `include_mtp`, set when speculative decoding is on) the draft layer
    remain backed by the shared GGUF file.
    """
    tensors = sorted(reader.tensors.items(), key=lambda item: item[1].offset)
    offsets = [tensor.offset for _, tensor in tensors]
    device_indices = set()
    host_indices = set()
    for name, bank in reader.banks.items():
        if name.startswith("mtp.") and not include_mtp or name == SHORT_HEAD:
            continue
        if only is not None and name not in only:
            continue
        indices = device_indices if bank["residency"] == "device" else host_indices
        for field in bank["fields"].values():
            for offset, rows, stride in field["segments"]:
                index = bisect_right(offsets, offset) - 1
                if index < 0:
                    raise ValueError(f"Qwen4 field precedes weight data: {name}")
                _, tensor = tensors[index]
                if rows <= 0 or stride <= 0 or offset + rows * stride > tensor.offset + tensor.nbytes:
                    raise ValueError(f"Qwen4 field extends outside its physical tensor: {name}")
                indices.add(index)
    return WeightPlan(
        tuple(tensors[index] for index in sorted(device_indices)),
        sum(tensors[index][1].nbytes for index in host_indices),
    )


def expert_staging_slots(sequences, verification_rows=0):
    """The slots of each offloaded layer that experts from RAM pass through. They hold no resident experts, so there are only as
    many as a step of a few rows misses. A step with more misses runs in parts."""
    return min(16, (verification_rows or min(sequences, 8)) * 8)


def sequence_slot_bytes(config, capacity, max_chunk, *, owned=None, host_qsa=()):
    """Device state for the layers a SYCL execution owns, including QSA indexes."""
    kinds = config["layer_types"]
    layers = range(len(kinds)) if owned is None else owned
    attention = {layer for layer in layers if kinds[layer] == "full_attention"}
    linear = sum(kinds[layer] == "linear_attention" for layer in layers)
    value_heads = config["linear_num_value_heads"]
    value_width = config["linear_value_head_dim"]
    key_heads = config["linear_num_key_heads"]
    gdn = linear * (value_heads * value_width * 128 * 4 + (2 * key_heads * 128 + value_heads * value_width) * 12)
    kv = len(attention.difference(host_qsa)) * config["num_key_value_heads"] * 516 * ((capacity + 63) // 64 * 64)
    ratio = config["indexer_compress_ratio"]
    index = 0
    if capacity > config["indexer_budget"] + ratio - 1:
        index = len(attention) * (min(capacity, max_chunk + ratio) * 256 + capacity // ratio * 130 +
                                  config["indexer_budget"] * 8)
    return gdn + kv + index + (1 << 20)


def snapshot_bytes(config, count, *, owned=None, folded_slots=0):
    """The recurrent states kept to return to any of ``count`` prefixes of a window, and those of the Engram layer. An engine
    that folds the accepted rows into its state keeps each row's inputs and convolution history instead (161 KiB), per slot."""
    kinds = config["layer_types"]
    linear = sum(kinds[layer] == "linear_attention" for layer in (range(len(kinds)) if owned is None else owned))
    if folded_slots:
        return (linear + 1) * count * folded_slots * (192 << 10)
    return count * (linear + 1) * (2 << 20)


@dataclass(frozen=True)
class OffloadPlan:
    planned_cache: bool
    device_bytes: int
    expert_layers: frozenset[int]
    banks: tuple[tuple[int, ...], ...]
    expert_bytes: int = 0
    store_bytes: int = 0
    qsa_layers: frozenset[int] = frozenset()
    qsa_pages: int = 0
    qsa_page_bytes: int = 0


def device_limit_bytes(placement):
    """The engine's device bytes under the VRAM limit (0: no limit)."""
    return (int(placement.vram_gib * 1024) << 20) - DRIVER_BYTES["sycl"] if placement.vram_gib is not None else 0


def plan_offload(reader, extents, tensor_indices, memory, working_bytes, slots, *,
                        capacity=0, host_layers=None, stream_qsa=False, host_ledger=None, device_ledger=None,
                        owned=None, skipped=frozenset(), held_bytes=0):
    """Plan one physical expert backing before either SYCL loader allocates device memory.

    `owned`: the layers this GPU executes as a stage of a layer split (None: all). Their weights alone are placed
    (`skipped`: the tensor indices of the other layers, which stay unplaced) and only their experts take cache slots.
    `held_bytes`: RAM of memory.ram_limit_gib that the token tables take, already in the host ledger."""
    placement = MemoryRequest.from_memory(memory)
    limit = placement.vram_gib
    device_bytes = device_limit_bytes(placement)
    if limit is not None and device_bytes <= 0:
        raise ValueError("VRAM limit is smaller than driver headroom")
    if limit is not None and device_ledger is not None:
        # What shares the card (a vision encoder's reserve, another engine) does not use up the driver's headroom.
        device_bytes = min(device_bytes, max(0, device_ledger.limit - device_ledger.used - DRIVER_BYTES["sycl"]))
        if not device_bytes:
            raise ValueError("The shared GPU memory budget is exhausted")
    fixed = host_layers or {}
    expert_layers = frozenset(fixed.get("experts", ()))
    qsa_layers = frozenset(fixed.get("qsa", ()))
    config = reader.config
    attention = frozenset(i for i, kind in enumerate(config["layer_types"]) if kind == "full_attention")
    if not qsa_layers <= attention:
        raise ValueError("host QSA layer must be a Qwen4 full-attention layer")
    planned_cache = limit is not None and not expert_layers
    if not planned_cache:
        banks = expert_planes(reader, sorted(expert_layers), tensor_indices, projection_view)
        return OffloadPlan(False, device_bytes, expert_layers, tuple(banks.values()), qsa_layers=qsa_layers)

    layers = [layer for layer in range(config["num_hidden_layers"]) if owned is None or layer in owned]
    attention = attention if owned is None else attention & owned
    banks = expert_planes(reader, layers, tensor_indices, projection_view)
    expert_bytes = sum(extents[i][1] for planes in banks.values() for i in planes)
    pages = slots * ((capacity + 63) // 64) if stream_qsa else 0
    page_bytes = 64 * config["num_key_value_heads"] * 516 if stream_qsa else 0
    kv_bytes = pages * page_bytes * len(attention)
    required = sum(size for i, (_, size) in enumerate(extents) if i not in skipped) - expert_bytes + working_bytes - kv_bytes
    ram = max(0, int(placement.ram_gib * (1 << 30)) - held_bytes) or None if placement.ram_gib is not None else None
    if ram is not None and host_ledger is not None:
        ram = min(ram, max(0, host_ledger.limit - host_ledger.used)) or None
    expert_grant = None
    if "expert_ram_mib" in memory:
        expert_grant = memory["expert_ram_mib"] << 20
        if ram is None or expert_grant > ram:
            raise ValueError("the SYCL expert RAM pool exceeds its stage grant")
        if expert_grant >= expert_bytes:
            raise ValueError("strict partial placement requires less RAM than the whole expert payload")
    block_store_bytes = None
    if placement.expert_blocks:
        experts = config["num_experts"]
        # ExpertTier allocates fixed-size blocks, with each plane aligned to
        # 256 bytes and every layer using the largest layer's block size.
        block_bytes = max(sum((extents[i][1] // experts + 255) // 256 * 256 for i in planes)
                          for planes in banks.values())
        block_store_bytes = len(banks) * experts * block_bytes + (256 << 20)
    plan = plan_experts(expert_bytes, required, device_bytes, ram, placement.backing.get("experts", "auto"),
                        kv_bytes, page_bytes, placement.backing.get("kv", "auto"), file_tier=placement.file_offload,
                        blocks=placement.expert_blocks, block_store_bytes=block_store_bytes,
                        expert_ram_grant=expert_grant)
    offload = plan.binding == "slots"
    streamed = plan.kv_binding == "streamed"
    return OffloadPlan(True, device_bytes, frozenset(layers) if offload else frozenset(),
                             tuple(banks.values()) if offload else (), expert_bytes if offload else 0,
                             plan.store_bytes, attention if streamed else qsa_layers,
                             pages if streamed else 0, page_bytes * len(attention) if streamed else 0)
