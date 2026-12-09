"""Public Shifter command line interface."""

from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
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
        if hasattr(namespace, self.dest):
            parser.error(f"{option_string} duplicates an option already supplied")
        setattr(namespace, self.dest, values)


class _SpecType(_StoreOnce):
    def __call__(self, parser, namespace, values, option_string=None):
        super().__call__(parser, namespace, "mtp" if values == "draft-mtp" else values, option_string)


class _StoreTrueOnce(_StoreOnce):
    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, nargs=0, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        super().__call__(parser, namespace, True, option_string)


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
                        "mtp_draft_head": "mtp_draft_head", "mtp_draft_arithmetic": "mtp_draft_arithmetic"},
    }
    fields = {group: {key: values[flag] for flag, key in mapping.items() if flag in values}
              for group, mapping in groups.items()}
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
                   **{key: value for key, value in fields.items() if value != {}})


def _launch_configuration(args):
    from shifter.configuration import load_profile, merge_server_settings

    values = vars(args)
    if "model" in values and "model_option" in values:
        raise ValueError("positional model and --model are mutually exclusive")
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


def _serve(args):
    from shifter.server.launch import prepare_profiles
    from shifter.server import serve
    import sys

    from shifter.server.console import Console, console_logging
    from shifter.startup import Startup
    from shifter.weights.hub import acquire_hub_file, is_hub_model, resolve_hub_file

    model = vars(args).get("model_option", vars(args).get("model"))
    hub = model is not None and is_hub_model(model)
    console = Console(sys.stderr)
    startup = Startup(console, total=5 if hub else 4)
    try:
        profiles, settings = _launch_configuration(args)
    except Exception:
        with startup.step("Resolve model"):
            raise
    with console_logging(console, settings.log_level):
        if hub:
            with startup.step("Resolve model"):
                startup.update(model)
                filename, revision = resolve_hub_file(model)
            with startup.step("Download GGUF"):
                profiles[0].model = acquire_hub_file(model, filename, revision, startup)
        elif model is not None:
            profiles[0].model = Path(model).expanduser()
        service = prepare_profiles(profiles, startup=startup, resolved_model=hub)
        if path := getattr(args, "export_profile", None):
            try:
                profile = profiles[0]
                export = profile.model_dump(mode="json", exclude_unset=True, exclude={"server"})
                export["model"] = str(profile.model.resolve())
                records = service.models()
                export["expected_bindings"] = {
                    row["id"]: row["pquant"].get("bindings", {}) for row in records
                }
                from shifter.weights.identity import artifact_identity

                placement = records[0]["pquant"].get("placement", {})
                effective = placement.get("resolved_placements", {})
                export["prepared_deployment"] = {
                    "version": 1,
                    "artifact_identity": artifact_identity(profile.model),
                    "placements": {row["resource"]: row["binding"] for row in placement.get("placements", [])
                                   if row["binding"] != "automatic"} if effective else {},
                    "resolved_placements": effective,
                    "caches": placement.get("caches", {}) if effective else {},
                    "cache_targets": placement.get("cache_targets", {}) if effective else {},
                }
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
    servep = commands.add_parser("serve", help="serve one model or one or more profiles",
                                 argument_default=argparse.SUPPRESS)
    servep.register("action", None, _StoreOnce)
    servep.register("action", "store_true", _StoreTrueOnce)
    servep.add_argument("model", nargs="?", help="local GGUF path or Hugging Face repository ID")
    servep.add_argument("-m", "--model", dest="model_option",
                        help="local GGUF path or Hugging Face repository ID")
    servep.add_argument("--served-model-name",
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
    servep.add_argument("--context-size", type=int)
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
    servep.add_argument("--max-batch-tokens", type=_positive_or_auto)
    servep.add_argument("--prefill-chunk-size", type=_positive_or_auto)
    servep.add_argument("--no-chunked-prefill", action="store_true")
    servep.add_argument("--recurrent-checkpoint-token-ids", type=json.loads, help=argparse.SUPPRESS)
    servep.add_argument("--recurrent-checkpoint-boundaries", type=json.loads, help=argparse.SUPPRESS)
    servep.add_argument("--speculative", metavar="{mtp,none}",
                        help="use MTP when the checkpoint supports it (default), or disable it with none")
    servep.add_argument("--spec-type", dest="speculative", action=_SpecType, choices=("draft-mtp", "none"),
                        help="speculative method (llama.cpp spelling)")
    servep.add_argument("--speculative-tokens", "--spec-draft-n-max", dest="speculative_tokens",
                        type=int, help="maximum MTP draft depth (default: 3)")
    servep.add_argument("--mtp-draft-head",
                        help="auto (default, use the GGUF declaration or LM head), full (reuse the LM head), "
                             "SQx-GyAmSn or INTx-Hy (default H512)")
    servep.add_argument("--mtp-draft-arithmetic", choices=("int8", "bf16"),
                        help="arithmetic for a generated MTP proposal head (default: int8)")
    servep.add_argument("--vram-limit-gib", type=int)
    servep.add_argument("--ram-limit-gib", type=int)
    servep.add_argument("--ssd-offload", action="store_true")
    servep.add_argument("--experts-backing", choices=("auto", "device", "ram", "file"))
    servep.add_argument("--kv-backing", choices=("auto", "device", "ram"))
    servep.add_argument("--engram-backing", choices=("auto", "ram", "file"))
    servep.add_argument("--mtp-experts-backing", choices=("auto", "device", "ram"))
    servep.add_argument("--temperature", type=float)
    servep.add_argument("--top-k", type=int)
    servep.add_argument("--top-p", type=float)
    servep.add_argument("--min-p", type=float)
    servep.add_argument("--seed", type=int)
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
        return 1


def runtime_main():
    return main(prog="shifter-runtime")


if __name__ == "__main__":
    raise SystemExit(main())
