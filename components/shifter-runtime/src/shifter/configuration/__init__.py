"""Validated, data-only Shifter launch profiles."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator, model_validator,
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
            "chunked_prefill", "max_output_rows",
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
            "engram": {"auto", "ram", "file"},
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
            if name == "ssd_offload" and type(mode) is bool:
                continue
            if name == "prefix_cache_mib" and type(mode) is int and mode > 0:
                continue
            if name == "expert_file_io" and mode in ("buffered", "direct"):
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
                     "expert_adapt_rounds": (0, (1 << 31) - 1)}
        for name, setting in value.items():
            if name == "memory_log" and type(setting) is bool:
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
        vocabulary = speculative.get("mtp_draft_vocabulary")
        if isinstance(vocabulary, str) and not Path(vocabulary).is_absolute():
            speculative["mtp_draft_vocabulary"] = str(path.parent / vocabulary)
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
