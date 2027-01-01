"""Validated, data-only Shifter launch profiles."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel, ConfigDict, Field, PrivateAttr, SecretStr, ValidationError, field_validator, model_validator,
)


class ServerSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=0, le=65535)
    api_key: SecretStr | None = None
    log_level: Literal["debug", "info", "warning", "error"] = "info"
    request_log: Literal["none", "input", "output", "both"] = "none"
    trust_remote_code: bool = False

    @field_validator("api_key")
    @classmethod
    def nonempty_key(cls, value):
        if value is not None and not value.get_secret_value():
            raise ValueError("api_key must be nonempty")
        return value


def validate_generation_defaults(defaults):
    """Normalize public defaults into the common request policy vocabulary."""
    from shifter.processing.generation import DEFAULTS, resolve_generation
    from shifter.processing.templates import ChatTemplate, validate_template_options

    result = dict(defaults)
    if "max_output_tokens" in result:
        if "max_tokens" in result:
            raise ValueError("max_output_tokens and max_tokens are aliases")
        cap = result.pop("max_output_tokens")
        if cap is not None:
            result["max_tokens"] = cap
    supported = {*DEFAULTS, "max_tokens", "chat_template_file", "chat_template_kwargs", "stream"}
    if unknown := result.keys() - supported:
        raise ValueError("unsupported generation defaults: " + ", ".join(sorted(unknown)))
    resolve_generation({}, result, set(), 2**63 - 1)
    if "stream" in result and not isinstance(result["stream"], bool):
        raise ValueError("stream default must be boolean")
    if "chat_template_kwargs" in result:
        validate_template_options(result["chat_template_kwargs"])
    if result.get("chat_template_file") is not None:
        path = Path(result["chat_template_file"])
        path = path.resolve(strict=True)
        ChatTemplate(path.read_text(), {})
        result["chat_template_file"] = str(path)
    return result


class PreparedDeployment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Literal[1]
    artifact_identity: str
    placements: dict[str, str] = Field(default_factory=dict)
    resolved_placements: dict[str, Any] = Field(default_factory=dict)
    caches: dict[str, int] = Field(default_factory=dict)
    cache_targets: dict[str, int] = Field(default_factory=dict)
    companions: dict[str, str] = Field(default_factory=dict)       # role -> identity of the separate file
    companion_files: dict[str, dict[str, str]] = Field(default_factory=dict)       # role -> its name, family and quantization, to read


class LayerStage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    backend: Literal["cuda", "hip", "sycl"]
    device_uuid: str
    stop_layer: int = Field(gt=0, strict=True)
    vram_limit_gib: int = Field(gt=0, strict=True)
    ram_limit_gib: int | None = Field(default=None, gt=0, strict=True)      # its part of memory.ram_limit_gib, on all or none
    expert_ram_mib: int | None = Field(default=None, gt=256, strict=True)


HeadWeight = Annotated[float, Field(ge=0, strict=True, allow_inf_nan=False)]
LayerShare = Annotated[float, Field(gt=0, strict=True, allow_inf_nan=False)]


class HeadRowCounts(BaseModel):
    """Exact LM head rows per stage, in stage order."""
    model_config = ConfigDict(extra="forbid")
    rows: list[Annotated[int, Field(ge=0, strict=True)]]


class SplitDevice(BaseModel):
    """A card an automatic layer split may use."""
    model_config = ConfigDict(extra="forbid")
    device_uuid: str                                # or a PCI address, or api:ordinal
    vram_limit_gib: int | None = Field(default=None, gt=0, strict=True)     # default: what is free
    layer_seconds: float | None = Field(default=None, gt=0)     # measured time of one layer; only the ratios matter


class LayerSplit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # "auto" chooses cards and cuts from the free memory of the cards in `devices`, or of every discrete GPU.
    stages: Annotated[list[LayerStage], Field(min_length=2)] | Literal["auto"]
    devices: list[SplitDevice] | None = Field(default=None, min_length=2)
    # auto: `devices` are candidates, of which the planner takes at least two in the order it finds best. fixed: all of them, in this order.
    device_order: Literal["auto", "fixed"] = "auto"
    layer_ratios: list[LayerShare] | None = None        # relative numbers of layers, one for each of `devices` in their fixed order
    head_rows: Annotated[int, Field(gt=0, strict=True)] | Literal["even", "layers"] | list[HeadWeight] | HeadRowCounts | None = None
    head_ratios: Literal["even", "layers"] | list[HeadWeight] | None = None
    # Rows and a split LM head always cross through the shared host-mediated bridge; both values name it.
    transport: Literal["auto", "generic"] = "auto"
    relay_cpu: int = Field(default=-1, ge=-1, lt=1024, strict=True)
    prefill_stage_tokens: int | None = Field(default=None, gt=8, le=8192, strict=True)
    prefill_stage_edge_tokens: int | None = Field(default=None, gt=8, le=8192, strict=True)
    retain_wide_expert_staging: bool = False

    @model_validator(mode="after")
    def check_head(self):
        if self.head_rows is not None and self.head_ratios is not None:
            raise ValueError("specify at most one of head_rows or head_ratios")
        setting = self.head_ratios if self.head_ratios is not None else self.head_rows
        stages = self.stages
        if stages == "auto":
            if self.device_order == "fixed":
                if self.devices is None:
                    raise ValueError("layer_split.device_order: fixed needs layer_split.devices")
                stages = self.devices           # one stage on each, in this order
            elif self.layer_ratios is not None or isinstance(setting, (int, list, HeadRowCounts)):
                raise ValueError("shares belong to stages in a known order: give layer_split.devices with device_order: fixed; "
                                 "a split that chooses its cards takes head_ratios even or layers")
            elif setting is None or isinstance(setting, str):
                return self
            if self.layer_ratios is not None and len(self.layer_ratios) != len(stages):
                raise ValueError(f"supply one layer share per device: {len(self.layer_ratios)} for {len(stages)}")
            if type(setting) is int:
                raise ValueError("one number of head rows belongs to explicit stages: use head_ratios or head_rows: {rows: [...]}")
        elif self.devices is not None or self.device_order != "auto" or self.layer_ratios is not None:
            raise ValueError("layer_split.devices, device_order and layer_ratios belong to stages: auto")
        if isinstance(setting, HeadRowCounts):
            if len(setting.rows) != len(stages):
                raise ValueError("supply one row count per stage")
        elif isinstance(setting, list) and (len(setting) != len(stages) or not any(setting)):
            raise ValueError("supply one weight per stage with at least one positive weight")
        return self


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    model: Path
    served_model_name: str | None = None
    recipe: str = "auto"
    recipe_revision: str | None = None
    logical_model_prefix: str = ""
    tokenizer: Path | None = None
    prepared_cache: bool = False
    cache_dir: Path | None = None
    context_size: int | str = "auto"
    defaults: dict[str, Any] = Field(default_factory=dict)
    locks: dict[str, Any] = Field(default_factory=dict)
    virtual_models: dict[str, dict[str, Any]] = Field(default_factory=dict)
    precision: dict[str, Any] = Field(default_factory=dict)
    linear_backend: Literal["native", "direct", "grouped", "marlin"] = "native"
    kernel_bindings: dict[str, str] = Field(default_factory=dict)
    region_bindings: dict[str, str] = Field(default_factory=dict)
    shi_execution: Literal["artifact", "three-product-dynamic"] = "artifact"
    layer_split: LayerSplit | None = None
    device_uuid: str | None = None
    device: int = Field(default=0, ge=0, strict=True)
    sampling_backend: Literal["auto", "native"] = "auto"
    cuda_graphs: bool = True
    packed_replay_inputs: bool = True
    kv_cache: dict[str, Any] = Field(default_factory=dict)
    memory: dict[str, Any] = Field(default_factory=dict)
    dev_overrides: dict[str, Any] = Field(default_factory=dict)
    prepared_deployment: PreparedDeployment | None = None
    expected_bindings: dict[str, dict[str, Any]] = Field(default_factory=dict)
    scheduling: dict[str, Any] = Field(default_factory=dict)
    recurrent_checkpoints: dict[str, Any] = Field(default_factory=dict)
    speculative: dict[str, Any] = Field(default_factory=dict)
    vision: dict[str, Any] = Field(default_factory=dict)
    server: ServerSettings = Field(default_factory=ServerSettings)
    # The files published beside `model` (weights.companions): set by a launch from a repository, never read from a file.
    _listing: Any = PrivateAttr(default=None)

    @field_validator("vision")
    @classmethod
    def validate_vision(cls, value):
        checks = {"enabled": lambda v: type(v) is bool, "projector": lambda v: isinstance(v, (str, Path)) and bool(str(v)),
                  "quant": lambda v: isinstance(v, str) and bool(v), "device_uuid": lambda v: isinstance(v, str) and bool(v),
                  "load": lambda v: v in ("lazy", "eager"), "residency": lambda v: v in ("resident", "elastic"),
                  "idle_timeout": lambda v: type(v) in (int, float) and 0 <= v < float("inf"),
                  "max_image_tokens": lambda v: type(v) is int and v > 0, "precision": lambda v: v in ("auto", "bf16", "int8")}
        for name, setting in value.items():
            if name not in checks or not checks[name](setting):
                raise ValueError(f"invalid vision.{name} setting")
        if "idle_timeout" in value and value.get("residency") != "elastic":
            raise ValueError("vision.idle_timeout needs vision.residency: elastic")
        return value

    @field_validator("served_model_name")
    @classmethod
    def validate_served_model_name(cls, value):
        if value is not None and not value.strip():
            raise ValueError("served_model_name must be nonempty")
        return value

    @field_validator("context_size")
    @classmethod
    def validate_context(cls, value):
        if value != "auto" and (not isinstance(value, int) or isinstance(value, bool) or value <= 0):
            raise ValueError("context_size must be auto or a positive integer")
        return value

    @field_validator("recipe")
    @classmethod
    def validate_recipe(cls, value):
        if not value:
            raise ValueError("recipe must be nonempty")
        return value

    @field_validator("scheduling")
    @classmethod
    def validate_scheduling(cls, value):
        allowed = {
            "max_sequences", "max_batch_tokens", "prefill_chunk_size",
            "chunked_prefill", "max_output_rows", "prompt_lookup",
        }
        unknown = set(value) - allowed
        if unknown:
            raise ValueError("unknown scheduling settings: " + ", ".join(sorted(unknown)))
        for name in ("max_sequences", "max_output_rows"):
            if name in value:
                item = value[name]
                if type(item) is not int or item <= 0:
                    raise ValueError(f"scheduling.{name} must be a positive integer")
        for name in ("max_batch_tokens", "prefill_chunk_size"):
            item = value.get(name, "auto")
            if item != "auto" and (
                isinstance(item, bool) or not isinstance(item, int) or item <= 0
            ):
                raise ValueError(f"scheduling.{name} must be auto or a positive integer")
        chunked = value.get("chunked_prefill", True)
        if not isinstance(chunked, bool):
            raise ValueError("scheduling.chunked_prefill must be boolean")
        if not isinstance(value.get("prompt_lookup", False), bool):
            raise ValueError("scheduling.prompt_lookup must be boolean")
        batch, chunk = value.get("max_batch_tokens"), value.get("prefill_chunk_size")
        if isinstance(batch, int) and isinstance(chunk, int) and chunk > batch:
            raise ValueError("prefill_chunk_size cannot exceed max_batch_tokens")
        if not chunked and isinstance(chunk, int):
            raise ValueError("prefill_chunk_size cannot be pinned when chunked prefill is disabled")
        return value

    @field_validator("memory")
    @classmethod
    def validate_memory(cls, value):
        backing_modes = {
            "experts": {"auto", "device", "ram", "file"},
            "kv": {"auto", "device", "ram"},
            "engram": {"auto", "ram", "file", "device"},
            "mtp_experts": {"auto", "device", "ram"},
        }
        for name, mode in value.items():
            resource = "kv" if name == "kv_placement" else name
            if resource in backing_modes:
                raise ValueError(f"memory.{name} was replaced by memory.backing.{resource}")
            if name in {"expert_cache_mib", "expert_host_cache_mib", "vram_headroom_mib"}:
                raise ValueError(f"memory.{name} was replaced by dev_overrides.{name}")
            if name == "backing" and isinstance(mode, dict):
                for resource, backing in mode.items():
                    if (resource not in backing_modes or not isinstance(backing, str)
                            or backing not in backing_modes[resource]):
                        raise ValueError("invalid memory.backing resource or value")
                continue
            if name in {"vram_limit_gib", "ram_limit_gib"} and type(mode) is int and 0 < mode < (1 << 34):
                continue
            if name in {"ssd_offload", "cpu_experts"} and type(mode) is bool:
                continue
            if name == "prefix_cache_mib" and type(mode) is int and mode > 0:
                continue
            if name == "expert_ram_mib" and type(mode) is int and 256 < mode < (1 << 34):
                continue
            if name == "expert_file_io" and mode in ("buffered", "direct"):
                continue
            if name == "arbitration" and mode in ("native", "shared"):   # who sizes the expert tier and the KV cache
                continue
            if name == "expert_profile" and isinstance(mode, str) and mode:
                continue
            if name in {"preempt", "elastic_workspace", "expert_prefetch", "expert_file_graphs"} and type(mode) is bool:
                continue
            raise ValueError(f"invalid memory.{name} setting")
        return value

    @field_validator("dev_overrides")
    @classmethod
    def validate_dev_overrides(cls, value):
        intervals = {"g4_sliced_columns": (0, 32), "narrow_moe_columns": (0, 8),
                     "expert_adapt_rounds": (0, (1 << 31) - 1),
                     # select CUDA kernels as for a card with fewer SMs or less L2
                     "multiprocessor_ceiling": (1, 1024), "l2_ceiling_kib": (64, 1 << 20),
                     # the block drafter's verify-window policy (DFlash2): see recipes/proposals.py
                     "draft_penalty_pct": (0, 400), "window_prior_pct": (10, 200), "window_decay_pm": (500, 999),
                     "window_weight_x10": (1, 200), "window_row_cost_pm": (0, 500), "window_quad_pm": (0, 100),
                     "window_margin_pm": (0, 500), "window_confidence": (0, 1), "window_lowest": (1, 3),
                     "window_trust": (0, 1), "window_trust_weight": (1, 1000), "window_time_price": (0, 2000), "draft_tree_temp": (5, 50),
                     # streamed KV: recent tokens kept on the GPU, and slots of its block cache (0 = sized automatically)
                     "kv_resident_tokens": (0, 1 << 24), "kv_cache_slots": (0, 1 << 16),
                     # output-head rows the block drafter scores (0 = the whole head)
                     "dflash2_head_rows": (0, 248320),
                     # NVIDIA: 1 converts the drafter's matrices to INT8 at load instead of running them as its file stores
                     # them, a control for comparisons.
                     "dflash2_runtime_q8": (0, 1),
                     "dflash2_causal": (0, 1), "dflash2_direct": (0, 1), "dflash2_chained": (0, 1),
                     # NVIDIA, several sequences: 0 lets a row's arithmetic depend on how many rows share its pass
                     "row_exact": (0, 1),
                     # greedy verification screens the output head with a 1-bit copy; 2 also runs the full head and compares
                     "screened_head": (0, 2),
                     # AMD through HIP: 0 replays steps as graphs, 1 launches them as a chain, 2 to 4 check and time the chain
                     "chain_launch": (0, 4),
                     # AMD through HIP: 1 runs narrow windows on the kernels of kernels/hip/pass as the experiment does, 2 also steps
                     # of one row and several sequences at once (both need row_exact)
                     "narrow_pass": (0, 2),
                     # its families with one activation scale a row instead of one per 128 columns: 1 linear attention, 2 full
                     # attention, 4 experts
                     "pass_row_scales": (0, 7)}
        for name, setting in value.items():
            if name in {"memory_log", "cpu_offload", "expert_team_warm", "expert_exchange", "wide_pass"} and type(setting) is bool:
                continue
            # the CPU expert worker's thread team: seven CPU IDs, and its spin window after a request
            if name == "expert_team_cores" and isinstance(setting, str) and (
                    not setting or (len(setting.split(",")) == 7 and all(c.isdigit() for c in setting.split(",")))):
                continue
            if name == "expert_team_active_us" and type(setting) is int and 0 <= setting <= 50000:
                continue
            # the expert-offloading thresholds (recipes/types/memory/offload.py)
            if name in {"expert_seed_tokens", "expert_admission_window"} and \
                    type(setting) is int and 1 <= setting <= 2048:
                continue
            if name == "expert_overlap_us" and type(setting) is int and 0 <= setting <= 100000:
                continue
            if name == "expert_promotion_bytes" and type(setting) is int and 0 < setting <= (1 << 30):
                continue
            # AMD through HIP, the experimental baseline only: a Radiance container whose drafter replaces the draft file's
            if name in {"dflash2_path", "dflash2_container"} and isinstance(setting, str):
                continue
            if name == "capability_ceiling" and type(setting) is int and setting in (86, 89):
                continue
            if name in intervals and type(setting) is int and intervals[name][0] <= setting <= intervals[name][1]:
                continue
            if name == "expert_cache_mib" and setting == "auto":
                continue
            if name in {"expert_cache_mib", "expert_host_cache_mib", "vram_headroom_mib"}:
                limit = 1 << (44 if name == "vram_headroom_mib" else 31)
                if type(setting) is int and 0 <= setting < limit:
                    continue
            raise ValueError("invalid development override")
        return value

    @field_validator("recurrent_checkpoints")
    @classmethod
    def validate_recurrent_checkpoints(cls, value):
        allowed = {"token_ids", "boundaries", "interval_tokens"}
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(
                "unknown recurrent checkpoint settings: "
                + ", ".join(sorted(unknown))
            )
        interval = value.get("interval_tokens", 0)
        if type(interval) is not int or interval < 0:
            raise ValueError("recurrent_checkpoints.interval_tokens must be a nonnegative integer")
        token_ids = value.get("token_ids", [])
        if (not isinstance(token_ids, list)
                or any(isinstance(item, bool) or not isinstance(item, int) or item < 0
                       for item in token_ids)
                or len(set(token_ids)) != len(token_ids)):
            raise ValueError(
                "recurrent_checkpoints.token_ids must be distinct nonnegative integers"
            )
        boundaries = value.get("boundaries", [])
        valid_boundaries = {"prefill_end", "turn_end"}
        if (not isinstance(boundaries, list)
                or any(not isinstance(item, str) or item not in valid_boundaries
                       for item in boundaries)
                or len(set(boundaries)) != len(boundaries)):
            raise ValueError(
                "recurrent_checkpoints.boundaries must contain distinct "
                "prefill_end or turn_end values"
            )
        return value

    @model_validator(mode="after")
    def validate_locks(self):
        unknown = set(self.locks) - set(self.defaults)
        if unknown:
            raise ValueError("locks require corresponding defaults: " + ", ".join(sorted(unknown)))
        return self


class DuplicateKeyError(ValueError):
    pass


class _UniqueLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in result
        except TypeError:
            raise ValueError(f"invalid profile key at line {key_node.start_mark.line + 1}") from None
        if duplicate:
            raise DuplicateKeyError(f"duplicate profile key at line {key_node.start_mark.line + 1}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def _is_relative_file(value):
    """A path relative to the profile, not `owner/repository[:QUANT]`."""
    from shifter.weights.hub import is_hub_model

    return isinstance(value, str) and not Path(value).is_absolute() and not is_hub_model(value)


def load_profile(path: str | Path) -> Profile:
    path = Path(path).resolve(strict=True)
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueLoader)
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        location = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        raise ValueError(f"invalid profile syntax{location} in {path}") from None
    except UnicodeError:
        raise ValueError(f"profile must be UTF-8: {path}") from None
    if not isinstance(data, dict):
        raise ValueError("profile must contain one mapping")
    for defaults in [data.get("defaults"), *(
            data.get("virtual_models", {}).values()
            if isinstance(data.get("virtual_models"), dict) else ())]:
        if isinstance(defaults, dict):
            for name in ("chat_template_file", "_chat_template_file"):
                if isinstance(defaults.get(name), str):
                    defaults[name] = str(path.parent / defaults[name])
    for key in ("model", "tokenizer", "cache_dir"):
        value = data.get(key)
        if isinstance(value, str) and not Path(value).is_absolute():
            data[key] = path.parent / value
    speculative = data.get("speculative")
    if isinstance(speculative, dict):
        for name in ("mtp_draft_vocabulary", "draft_model"):
            value = speculative.get(name)
            if _is_relative_file(value):
                speculative[name] = str(path.parent / value)
    vision = data.get("vision")
    if isinstance(vision, dict) and _is_relative_file(vision.get("projector")):
        vision["projector"] = str(path.parent / vision["projector"])
    try:
        return Profile.model_validate(data)
    except ValidationError as error:
        # Validation details can contain user-provided keys, values, and messages.
        for item in error.errors(include_input=False):
            cause = item.get("ctx", {}).get("error")
            if item["loc"] == ("memory",) and cause and " was replaced by " in str(cause):
                raise ValueError(str(cause)) from None
        known_fields = Profile.model_fields.keys()
        fields = sorted({
            item["loc"][0] for item in error.errors(include_input=False, include_context=False)
            if item["loc"] and item["loc"][0] in known_fields
        })
        location = f" ({', '.join(fields)})" if fields else ""
        raise ValueError(f"invalid profile settings{location} in {path}") from None


def merge_server_settings(profiles: list[Profile], overrides: dict[str, Any]) -> ServerSettings:
    values = ServerSettings().model_dump()
    for field in values:
        if field in overrides:
            values[field] = overrides[field]
            continue
        explicit = [getattr(p.server, field) for p in profiles if field in p.server.model_fields_set]
        if explicit and any(item != explicit[0] for item in explicit[1:]):
            raise ValueError(f"profiles disagree on server.{field}")
        if explicit:
            values[field] = explicit[0]
    return ServerSettings.model_validate(values)


__all__ = ["DuplicateKeyError", "Profile", "ServerSettings", "load_profile", "merge_server_settings"]
