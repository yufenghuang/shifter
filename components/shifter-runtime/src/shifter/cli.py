"""Public Shifter command line interface."""

from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path


def _recipes(args):
    from shifter.recipes.resolution import builtin_recipes
    candidates=builtin_recipes()
    if args.model:
        from shifter.weights import inspect_artifact
        from shifter.recipes.contracts import RecipeContext
        context=RecipeContext(inspect_artifact(args.model),{},Path(__file__).parent)
        candidates=tuple(r for r in candidates if r.supports(context))
    inspections = dict.fromkeys(r.inspect_component for r in candidates if r.inspect_component)
    for inspect in inspections:
        inspections[inspect] = inspect()
    rows = [
        {"id": r.id, "runtime_type": r.runtime_type, "architecture": r.architecture,
         "native_component": inspections.get(r.inspect_component), "preparation_required": True}
        for r in candidates
    ]
    print(json.dumps(rows, indent=2))
    return 0


def _profiles(args):
    """Read configured local profile files; never import candidate implementations."""
    from shifter.configuration import load_profile
    from shifter.recipes.resolution import builtin_recipes
    candidates = builtin_recipes()
    target = Path(args.model).expanduser().resolve() if args.model else None
    artifact = None
    if target is not None:
        from shifter.weights import inspect_artifact
        artifact = inspect_artifact(target)
    bundled = Path(__file__).parent/'profiles'
    roots = args.directory or ([bundled] if bundled.is_dir() else [])
    files = set()
    for directory in roots:
        directory = Path(directory).expanduser().resolve()
        if not directory.is_dir():
            raise ValueError('profile directory does not exist: ' + str(directory))
        for suffix in ('*.yaml', '*.yml', '*.json'):
            files.update(directory.glob(suffix))
    rows = []
    for path in sorted(files):
        try:
            profile = load_profile(path)
        except (ValueError, OSError) as error:
            # Do not echo profile contents, which can include server credentials.
            rows.append({'path': str(path), 'status': 'invalid',
                         'error_type': type(error).__name__})
            continue
        if target is not None and profile.model.resolve() != target:
            continue
        matching = [r for r in candidates if profile.recipe in ('auto', r.id)]
        if artifact is not None:
            from shifter.recipes.contracts import RecipeContext
            context = RecipeContext(artifact, profile.model_dump(), path.parent)
            matching = [r for r in matching if r.supports(context)]
        rows.append({'path': str(path), 'model': str(profile.model),
                     'recipe': profile.recipe, 'candidates': [r.id for r in matching],
                     'status': 'pending_preparation' if matching else 'incompatible',
                     'preparation_required': True})
    print(json.dumps(rows, indent=2))
    return 0


def _inspect(args):
    from collections import Counter
    from shifter.weights import inspect_artifact
    a=inspect_artifact(args.model)
    result = {"path":str(a.path),"architecture":a.architecture,
        "name":a.metadata['name'],"contract":a.metadata['contract'],
        "codecs":dict(Counter(w['codec'] for w in a.metadata['weights'])),
        "components":list(a.metadata['model_components']),"modes":dict(a.modes)}
    if 'profile_defaults' in a.metadata:
        result['profile_defaults'] = a.metadata['profile_defaults']
    if args.projections:
        from dataclasses import asdict
        result["projections"] = [asdict(use) for use in a.metadata["projection_uses"]]
    print(json.dumps(result, indent=2))
    return 0


def _profile(args):
    from shifter.configuration import load_profile
    print(load_profile(args.path).model_dump_json(indent=2))
    return 0


_SERVER_FLAGS = ("host", "port", "api_key", "log_level", "request_log", "trust_remote_code")


class _StoreOnce(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if values is argparse.SUPPRESS:
            return
        name = option_string or self.dest
        if hasattr(namespace, self.dest):
            earlier = parser.supplied.get(self.dest, name)
            parser.error(f"{name} is given twice" if earlier == name else f"{earlier} and {name} are the same setting: give one of them")
        parser.supplied[self.dest] = name
        setattr(namespace, self.dest, values)


class _SpecType(_StoreOnce):
    def __call__(self, parser, namespace, values, option_string=None):
        super().__call__(parser, namespace, values.removeprefix("draft-"), option_string)


class _HubModel(_StoreOnce):
    def __call__(self, parser, namespace, values, option_string=None):
        from shifter.weights.hub import is_hub_model

        if not is_hub_model(values):
            parser.error(f"{option_string} takes OWNER/REPO[:QUANT] of Hugging Face, not {values!r}: a file goes to -m")
        super().__call__(parser, namespace, values, option_string)


class _ListDevices(argparse.Action):
    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, nargs=0, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        parser.exit(_devices(None))


class _Elsewhere(argparse.Action):
    """An option of llama.cpp that Shifter has another control for. ``const`` says which."""

    def __init__(self, option_strings, dest, const, **kwargs):
        super().__init__(option_strings, dest, nargs="?", const=const, help=argparse.SUPPRESS, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        parser.error(f"{option_string} of llama.cpp has no equal in Shifter: {self.const}")


def _shares(text, *words):
    """Relative numbers separated by commas, or one of ``words``."""
    if text in words:
        return text
    try:
        numbers = [float(part) for part in text.replace("/", ",").split(",")]
    except ValueError:
        numbers = []
    if not numbers or any(not math.isfinite(number) or number < 0 for number in numbers) or not any(numbers):
        raise argparse.ArgumentTypeError(f"expected {', '.join((*words, ''))}{'or ' if words else ''}numbers from zero up like 2,1,1, not {text!r}")
    return numbers


def _head_split(text):
    if text == "auto":
        raise argparse.ArgumentTypeError("a head division chosen by measurement does not exist yet: use last, even, layers or shares like 2,1,1")
    return _shares(text, "last", "even", "layers")


def _placement(values):
    """The part of a profile that says which GPUs hold which layers and rows of the output head."""
    named = [part.strip() for part in values["device"].split(",")] if "device" in values else []
    if "device" in values and not all(named):
        raise ValueError("--device takes a GPU, several separated by commas, or all")
    if any(name.lower() in ("none", "cpu") for name in named):
        raise ValueError("--device: Shifter runs models on GPUs only; `shifter devices` lists them")
    if "all" in named and len(named) > 1:
        raise ValueError("--device all already names every GPU")
    several = len(named) > 1
    layers, head = values.get("tensor_split"), values.get("head_split")
    for option, shares in (("--tensor-split", layers), ("--head-split", head)):
        if not isinstance(shares, list):
            continue
        if not several:
            raise ValueError(f"{option} {','.join(f'{share:g}' for share in shares)} needs the GPUs in their order, like --device cuda:0,hip:0")
        if len(shares) != len(named):
            raise ValueError(f"{option} gives {len(shares)} shares for the {len(named)} GPUs of --device")
    if layers and not all(layers):
        raise ValueError("--tensor-split: a GPU without layers does not belong in --device")
    if head and not several and named != ["all"]:
        raise ValueError("--head-split divides the output head of a model on several GPUs: name them with --device")
    if not named:
        return {}
    if not several and named != ["all"]:
        return {"device_uuid": named[0]}
    split = {"stages": "auto"}
    if several:
        split.update(devices=[{"device_uuid": name} for name in named], device_order="fixed")
    if layers:
        split["layer_ratios"] = layers
    if head and head != "last":             # the last stage has the whole head without a word
        split["head_ratios"] = head
    return {"layer_split": split}


class _StoreTrueOnce(_StoreOnce):
    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, nargs=0, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        super().__call__(parser, namespace, True, option_string)


def _devices(_args):
    from shifter.recipes.card import cards, describe
    from shifter.runtime.devices import discover

    inventory = discover()
    found = cards(inventory)
    for index, card in enumerate(found):
        print(f"GPU {index}  {describe(card)}: " + (f"not usable, {card.unusable}" if card.unusable else "ready"))
    if not found:
        print("No NVIDIA, AMD or Intel GPU found.")
    for api, reason in inventory.unavailable.items():
        print(f"{api}: no driver ({reason})")
    return 0


def _direct_profile(args):
    from shifter.configuration import Profile

    values = vars(args)
    names = ("temperature", "top_k", "top_p", "min_p", "seed", "repeat_penalty",
             "frequency_penalty", "presence_penalty", "repeat_last_n", "stop",
             "stop_token_ids", "ignore_eos", "max_tokens", "chat_template_file",
             "chat_template_kwargs", "stream")
    defaults = {name: values[name] for name in names if name in values}
    locks = ["max_tokens" if name == "max_output_tokens" else name
             for name in values.get("lock", [])]
    if set(locks) - defaults.keys():
        raise ValueError("--lock requires an explicitly supplied generation default")
    groups = {
        "precision": {"activation_dtype": "activations"},
        "kv_cache": {"kv_cache_dtype": "dtype", "kv_cache_rotation": "rotation",
                     "kv_cache_group_size": "group_size", "kv_cache_scale": "scale"},
        "scheduling": {"max_sequences": "max_sequences", "max_batch_tokens": "max_batch_tokens",
                       "prefill_chunk_size": "prefill_chunk_size"},
        "recurrent_checkpoints": {"recurrent_checkpoint_token_ids": "token_ids",
                                  "recurrent_checkpoint_boundaries": "boundaries"},
        "speculative": {"speculative": "method", "speculative_tokens": "max_tokens",
                        "mtp_draft_head": "mtp_draft_head", "mtp_draft_arithmetic": "mtp_draft_arithmetic",
                        "draft_model": "draft_model", "draft_family": "draft_family", "draft_quant": "draft_quant", "draft_tree": "draft_tree",
                        "verify_width": "verify_width"},
        "vision": {"mmproj": "projector", "vision_quant": "quant", "vision_device": "device_uuid", "vision_load": "load",
                   "vision_precision": "precision", "max_image_tokens": "max_image_tokens",
                   "vision_residency": "residency", "vision_idle_timeout": "idle_timeout"},
    }
    fields = {group: {key: values[flag] for flag, key in mapping.items() if flag in values}
              for group, mapping in groups.items()}
    split = _placement(values)
    if "no_mmproj" in values:
        if fields["vision"]:
            raise ValueError("--no-mmproj cannot be combined with other vision options")
        fields["vision"] = {"enabled": False}
    elif str(fields["vision"].get("projector", "")).lower() == "auto":
        fields["vision"]["enabled"] = bool(fields["vision"].pop("projector"))
    memory = {name: values[name] for name in ("vram_limit_gib", "ram_limit_gib", "ssd_offload") if name in values}
    backing = {resource: values[resource + "_backing"] for resource in ("experts", "kv", "engram", "mtp_experts")
               if resource + "_backing" in values}
    if backing:
        memory["backing"] = backing
    fields["memory"] = memory
    if "no_chunked_prefill" in values:
        fields["scheduling"]["chunked_prefill"] = False
    fields.update({name: values[name] for name in
                   ("recipe", "recipe_revision", "logical_model_prefix", "tokenizer", "context_size",
                    "cache_dir", "prepared_cache")
                   if name in values})
    model = values.get("model_option", values.get("model"))
    return Profile(model=model, served_model_name=values.get("served_model_name", model),
                   defaults=defaults, locks={name: defaults[name] for name in locks},
                   **split, **{key: value for key, value in fields.items() if value != {}})


def _launch_configuration(args):
    from shifter.configuration import load_profile, merge_server_settings

    values = vars(args)
    if "model" in values and "model_option" in values:
        raise ValueError("a positional model and --model (-m, -hf) are mutually exclusive")
    if "profiles" in values:
        extras = values.keys() - {"command", "run", "profiles", "export_profile", *_SERVER_FLAGS}
        if extras:
            names = ", ".join(sorted({"model": "positional model", "model_option": "--model",
                                      "max_tokens": "--max-output-tokens"}.get(
                                          name, "--" + name.replace("_", "-")) for name in extras))
            raise ValueError(f"--profile accepts only server overrides; got {names}")
        profiles = [load_profile(path) for path in args.profiles]
    else:
        if "model" not in values and "model_option" not in values:
            raise ValueError("serve requires a model path, Hugging Face repository ID, or --profile")
        profiles = [_direct_profile(args)]
    if "export_profile" in values and len(profiles) != 1:
        raise ValueError("--export-profile requires a single profile")
    settings = merge_server_settings(profiles, {name: values[name] for name in _SERVER_FLAGS
                                                if name in values})
    if settings.trust_remote_code:
        raise ValueError("remote component loading is unsupported")
    if settings.request_log != "none":
        raise ValueError("request content logging is unsupported")
    return profiles, settings


def replayable_profile(profile, records):
    """The launch inputs of a prepared model, and the bindings a replay must reach. ``records`` is `/v1/models`' list."""
    export = profile.model_dump(mode="json", exclude_unset=True, exclude={"server"})
    export["model"] = str(profile.model.resolve())
    export["expected_bindings"] = {
        row["id"]: row["pquant"].get("bindings", {}) for row in records
    }
    from shifter.weights.identity import artifact_identity

    placement = records[0]["pquant"].get("placement", {})
    effective = placement.get("resolved_placements", {})
    files = placement.get("companions", {}).get("files", {})
    if drafter := files.get("drafter"):                 # replay these files, not another search
        export["speculative"] = {key: value for key, value in export.get("speculative", {}).items() if key not in ("draft_quant", "draft_family")}
        export["speculative"].update(method=drafter["method"], draft_model=drafter["path"])
    automatic = placement.get("companions", {}).get("automatic", {})             # what an automatic choice ended at
    if "method" in automatic and not files.get("drafter"):
        export["speculative"] = {} if automatic["method"] == "none" else export.get("speculative", {})
        export["speculative"]["method"] = automatic["method"]
    if "context_size" in automatic:
        export["context_size"] = automatic["context_size"]
    if projector := files.get("projector"):
        export["vision"] = {key: value for key, value in export.get("vision", {}).items() if key != "quant"}
        export["vision"]["projector"] = projector["path"]
    elif placement.get("companions", {}).get("reasons", {}).get("projector"):
        export["vision"] = {"enabled": False}
    if split := placement.get("automatic_split"):       # replay this split, not another plan
        export.update(layer_split=split["layer_split"], memory=split["memory"])
    export["prepared_deployment"] = {
        "version": 1,
        "artifact_identity": artifact_identity(profile.model),
        "placements": {row["resource"]: row["binding"] for row in placement.get("placements", [])
                       if row["binding"] != "automatic"} if effective else {},
        "resolved_placements": effective,
        "caches": placement.get("caches", {}) if effective else {},
        "cache_targets": placement.get("cache_targets", {}) if effective else {},
        "companions": {role: file["identity"] for role, file in files.items()},
        "companion_files": {role: {key: file[key] for key in ("name", "family", "quant") if file.get(key)} for role, file in files.items()},
    }
    return export


def _serve(args):
    from shifter.server.launch import prepare_profiles
    from shifter.server import serve
    import sys

    from shifter.server.console import Console, console_logging
    from shifter.server.summary import banner, model_name
    from shifter.startup import Startup
    from shifter.weights.companions import select_target
    from shifter.weights.hub import is_hub_model, list_hub_files, split_variant

    model = vars(args).get("model_option", vars(args).get("model"))
    hub = model is not None and is_hub_model(model)
    console = Console(sys.stderr)
    startup = Startup(console, total=4)
    try:
        profiles, settings = _launch_configuration(args)
    except Exception:
        with startup.step("Resolve model"):
            raise
    with console_logging(console, settings.log_level):
        banner(console, _installed_version())

        def acquire():
            repository, variant = split_variant(model)
            listing = list_hub_files(repository)
            filename = select_target(listing.names, variant, where=listing.where)
            startup.about(model_name(filename))
            profiles[0].model = listing.acquire(filename, startup)
            profiles[0]._listing = listing

        if model is not None and not hub:
            profiles[0].model = Path(model).expanduser()
        service = prepare_profiles(profiles, startup=startup, acquire=acquire if hub else None)
        if path := getattr(args, "export_profile", None):
            try:
                export = replayable_profile(profiles[0], service.models())
                with path.open("x", encoding="utf-8") as destination:
                    json.dump(export, destination, indent=2)
                    destination.write("\n")
            except BaseException:
                service.close()
                raise
        serve(service, settings, startup=startup, console=console)
    return 0


def _positive_or_auto(value):
    if value == "auto":
        return value
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer or auto")
    return number


def _one_name(value):
    if "," in value:
        raise argparse.ArgumentTypeError("a model is served under one name; virtual_models of a profile adds others")
    return value


def _installed_version():
    try:
        return version("shifter-runtime")
    except PackageNotFoundError:
        return "unknown"


def parser(prog="shifter"):
    result = argparse.ArgumentParser(prog=prog)
    result.add_argument("--version", action="version", version=f"%(prog)s {_installed_version()}")
    commands = result.add_subparsers(dest="command", required=True)
    recipes = commands.add_parser("recipes", help="list bundled recipe declarations")
    recipes.add_argument("action",nargs="?",choices=("list",),default="list")
    recipes.add_argument("--model",type=Path,help="filter by artifact metadata; preparation checks execution compatibility")
    recipes.set_defaults(run=_recipes)
    profiles = commands.add_parser("profiles", help="list data-only local serving profiles")
    profiles.add_argument("action", nargs="?", choices=("list",), default="list")
    profiles.add_argument("--directory", type=Path, action="append", help="configured local profile directory; repeatable")
    profiles.add_argument("--model", type=Path, help="filter by the profile's model artifact")
    profiles.set_defaults(run=_profiles)
    inspection=commands.add_parser("inspect",help="read model metadata without uploading weights")
    inspection.add_argument("model",type=Path)
    inspection.add_argument("--projections", action="store_true", help="include logical slices and scale domains")
    inspection.set_defaults(run=_inspect)
    profile = commands.add_parser("profile", help="validate a profile document")
    profile.add_argument("path")
    profile.set_defaults(run=_profile)
    commands.add_parser("devices", help="list the GPUs of this machine and the backend that runs each").set_defaults(run=_devices)
    servep = commands.add_parser("serve", help="serve one model or one or more profiles",
                                 argument_default=argparse.SUPPRESS)
    servep.register("action", None, _StoreOnce)
    servep.register("action", "store_true", _StoreTrueOnce)
    servep.add_argument("model", nargs="?", help="local GGUF path or Hugging Face repository ID")
    servep.usage = f"{prog} serve [MODEL | -hf OWNER/REPO[:QUANT] | --profile FILE...] [options]"
    servep.supplied = {}            # setting -> the spelling that gave it
    servep.add_argument("-m", "--model", dest="model_option",
                        help="local GGUF path or Hugging Face repository ID")
    servep.add_argument("-hf", "-hfr", "--hf-repo", dest="model_option", action=_HubModel, metavar="OWNER/REPO[:QUANT]",
                        help="model of a Hugging Face repository")
    servep.add_argument("--list-devices", action=_ListDevices, help="list the GPUs as `shifter devices` does, and exit")
    servep.add_argument("-a", "--alias", "--served-model-name", dest="served_model_name", type=_one_name,
                        help="API model ID (defaults to the supplied repository ID or local path)")
    servep.add_argument("--profile", dest="profiles", nargs="+")
    servep.add_argument("--export-profile", type=Path, help="write a replayable profile with prepared bindings")
    servep.add_argument("--recipe")
    servep.add_argument("--recipe-revision", help=argparse.SUPPRESS)
    servep.add_argument("--logical-model-prefix")
    servep.add_argument("--tokenizer", type=Path, help=argparse.SUPPRESS)
    servep.add_argument("--host")
    servep.add_argument("--port", type=int)
    servep.add_argument("--api-key")
    servep.add_argument("--log-level", choices=("debug","info","warning","error"))
    servep.add_argument("--request-log", choices=("none","input","output","both"), help=argparse.SUPPRESS)
    servep.add_argument("--trust-remote-code", action="store_true", help=argparse.SUPPRESS)
    servep.add_argument("-c", "--ctx-size", "--context-size", dest="context_size", type=int,
                        help="most tokens of one request, prompt and answer together (default: for Qwen4 262,144 if it fits in VRAM beside the model and its drafter, else 65,536 or 8,192; for other models 8,192)")
    servep.add_argument("--prepared-cache", action="store_true",
                        help="build and reuse a prepared weight cache before serving")
    servep.add_argument("--cache-dir", type=Path, help="directory for prepared model caches")
    servep.add_argument("--activation-dtype")
    servep.add_argument("--kv-cache-dtype", choices=("auto", "int8-protected", "int8", "bf16", "bfloat16"),
                        help="KV cache mode (default: rotated INT8 with query protection)")
    servep.add_argument("--kv-cache-rotation", choices=("none","qk","v","qkv"),
                        help="KV rotation (default: qkv for INT8, none for BF16)")
    servep.add_argument("--kv-cache-group-size", help=argparse.SUPPRESS)
    servep.add_argument("--kv-cache-scale", type=float, help=argparse.SUPPRESS)
    servep.add_argument("-np", "--parallel", "--max-sequences", dest="max_sequences", type=int,
                         help="concurrent request slots for this model (positive integer)")
    servep.add_argument("-b", "--batch-size", "--max-batch-tokens", dest="max_batch_tokens", type=_positive_or_auto,
                        help="most tokens of one step over all requests: prompts, decoding and drafts to verify")
    servep.add_argument("-ub", "--ubatch-size", "--prefill-chunk-size", dest="prefill_chunk_size", type=_positive_or_auto,
                        help="most tokens of one prompt in a step; it does not limit decoding or verification")
    servep.add_argument("--no-chunked-prefill", action="store_true")
    servep.add_argument("--recurrent-checkpoint-token-ids", type=json.loads, help=argparse.SUPPRESS)
    servep.add_argument("--recurrent-checkpoint-boundaries", type=json.loads, help=argparse.SUPPRESS)
    servep.add_argument("--speculative", metavar="{auto,mtp,dflash2,none}",
                        help="the MTP weights of the model, a DFlash2 drafter file, or none. auto (default) takes what the model's recipe prefers "
                             "and memory allows: for Qwen4 DFlash2 with the DBlaze-V4 SQ4 drafter, else MTP, else none; the startup report says which and why")
    servep.add_argument("-md", "--model-draft", "--spec-draft-model", "--draft-model", dest="draft_model", metavar="FILE|OWNER/REPO[:QUANT]",
                        help="separate drafter weights (default: the matching file beside the model)")
    servep.add_argument("--draft-family", metavar="{auto,NAME}",
                        help="drafter checkpoint, if the model has several, like dblaze-v4 or radixark for Qwen4 (default: the one its recipe prefers)")
    servep.add_argument("--draft-quant", metavar="QUANT",
                        help="quantization of the drafter found beside the model (default: SQ4)")
    servep.add_argument("-mm", "--mmproj", metavar="auto|FILE|OWNER/REPO[:QUANT]",
                        help="accept images, with this vision projector; auto: the one published with the model (default: text only)")
    servep.add_argument("--vision-quant", metavar="QUANT",
                        help="accept images, with the projector of this quantization beside the model (default: BF16; SQ4 needs the least GPU memory)")
    servep.add_argument("--no-mmproj", action="store_true", help="serve text only, the default: no projector is downloaded or loaded")
    servep.add_argument("-mmdev", "--mmproj-device", "--vision-device", dest="vision_device", metavar="GPU", help="GPU of the vision encoder (default: the input stage's)")
    servep.add_argument("--vision-load", choices=("lazy", "eager"), help="load the vision encoder at the first image or at start (default: at start, or at the first image with elastic residency)")
    servep.add_argument("--vision-residency", choices=("resident", "elastic"),
                        help="elastic: close an idle vision encoder and lend its GPU memory to the model's caches (default: resident)")
    servep.add_argument("--vision-idle-timeout", type=float, metavar="SECONDS",
                        help="how long an elastic vision encoder stays loaded after its last image (default: 120; 0: not at all)")
    servep.add_argument("--vision-precision", choices=("auto", "bf16", "int8"))
    servep.add_argument("--max-image-tokens", type=int, help="largest image, in target rows; larger ones are scaled down")
    servep.add_argument("--spec-type", dest="speculative", action=_SpecType, choices=("draft-mtp", "draft-dflash2", "none"),
                        help="speculative method (llama.cpp spelling)")
    servep.add_argument("--speculative-tokens", "--spec-draft-n-max", dest="speculative_tokens",
                        type=int, help="most tokens that a round drafts and verifies (default: MTP 3, DFlash2 7)")
    servep.add_argument("--draft-tree", action=argparse.BooleanOptionalAction,
                        help="verify draft trees (default where the drafter offers several candidates), or with --no-draft-tree lines of drafts")
    servep.add_argument("--verify-width", type=lambda text: text if text == "adaptive" else int(text), metavar="{adaptive,ROWS}",
                        help="rows of every verification round, or adaptive (default): chosen round by round. Independent of --draft-tree")
    servep.add_argument("--mtp-draft-head",
                        help="auto (default, use the GGUF declaration or LM head), full (reuse the LM head), "
                             "SQx-GyAmSn or INTx-Hy (default H512)")
    servep.add_argument("--mtp-draft-arithmetic", choices=("int8", "bf16"),
                        help="arithmetic for a generated MTP proposal head (default: int8)")
    servep.add_argument("-dev", "--device", dest="device", metavar="GPU[,GPU...]|all",
                        help="the GPU to serve on (default: the supported one with the most memory); several, of any vendors, each to hold a "
                             "part of the layers in this order; or all, to let Shifter choose the GPUs and their order. A GPU is a PCI address, "
                             "UUID or api:index (cuda:0, hip:0, level_zero:0) as `shifter devices` lists them")
    servep.add_argument("-ts", "--tensor-split", dest="tensor_split", metavar="N,N,...", type=_shares,
                        help="relative numbers of layers for the GPUs of --device: 4,3,3 gives 16, 12 and 12 of 40 layers. Whole layers are "
                             "divided, not matrices (default: by the memory of the GPUs)")
    servep.add_argument("--head-split", metavar="last|even|layers|N,N,...", type=_head_split,
                        help="which GPUs hold the rows of the output head: the last one (default), all evenly, by their layers, or in the given "
                             "shares, where 0 leaves a GPU out. Greedy steps of a single request without drafts use the division; for all others "
                             "the last GPU scores the whole vocabulary")
    servep.add_argument("--vram-limit-gib", type=int)
    servep.add_argument("--ram-limit-gib", type=int)
    servep.add_argument("--ssd-offload", action="store_true")
    servep.add_argument("--experts-backing", choices=("auto", "device", "ram", "file"))
    servep.add_argument("--kv-backing", choices=("auto", "device", "ram"))
    servep.add_argument("--engram-backing", choices=("auto", "ram", "file"))
    servep.add_argument("--mtp-experts-backing", choices=("auto", "device", "ram"))
    servep.add_argument("--temp", "--temperature", dest="temperature", type=float)
    servep.add_argument("--top-k", type=int)
    servep.add_argument("--top-p", type=float)
    servep.add_argument("--min-p", type=float)
    servep.add_argument("-s", "--seed", dest="seed", type=int)
    servep.add_argument("--repeat-penalty", type=float)
    servep.add_argument("--frequency-penalty", type=float)
    servep.add_argument("--presence-penalty", type=float)
    servep.add_argument("--repeat-last-n", type=int)
    servep.add_argument("--stop", action="append")
    servep.add_argument("--stop-token-ids", type=json.loads)
    servep.add_argument("--ignore-eos", action="store_true")
    servep.add_argument("--lock", action="append")
    servep.add_argument("--max-output-tokens", dest="max_tokens", type=int)
    servep.add_argument("--chat-template-file", type=Path)
    servep.add_argument("--chat-template-kwargs", type=json.loads)
    servep.add_argument("--stream", action="store_true")
    for names, instead in (
            (("-ngl", "--gpu-layers", "--n-gpu-layers"), "--vram-limit-gib, --ram-limit-gib and --experts-backing say how much memory the model may take and where its experts go"),
            (("-sm", "--split-mode"), "several GPUs in --device always divide whole layers; --head-split divides the output head"),
            (("-ctk", "--cache-type-k", "-ctv", "--cache-type-v"), "--kv-cache-dtype sets keys and values together")):
        servep.add_argument(*names, dest="elsewhere", action=_Elsewhere, const=instead)
    servep.set_defaults(run=_serve)
    return result


def main(argv=None, *, prog="shifter"):
    try:
        arguments = parser(prog).parse_args(argv)
        return arguments.run(arguments)
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        import sys
        print(f"{prog}: {error}", file=sys.stderr)
        from shifter.runtime.scheduler import SchedulerStalled
        if isinstance(error, SchedulerStalled):
            # A thread is still inside the driver. Ending normally would destroy what it uses, or wait for it for ever.
            import os
            sys.stderr.flush()
            os._exit(70)
        return 1


def runtime_main():
    return main(prog="shifter-runtime")


if __name__ == "__main__":
    raise SystemExit(main())
