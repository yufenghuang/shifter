"""Resolve the separate files a model may use, a speculative drafter and a vision projector, before anything is allocated.

A recipe that can read such files names a `CompanionSupport` in its declaration. `resolve_companions` takes the settings of
a profile and the files beside the target (`weights/companions.py`), and returns the profile with an explicit path for each
file it will use, and a record of what was found and why. A path the user names always wins and must fit. A drafter that
was asked for must be found: another one never takes its place. A model serves text only unless the profile asks for images.

A recipe may prefer speculative methods, and offer several context sizes, where the profile names none (`CompanionSupport.automatic`,
`contexts`). `AutomaticChoice` holds the plans in that order; the launch takes the first that can be resolved and prepared, and reports
why it passed over the others.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from importlib import import_module
import logging
from pathlib import Path
from typing import Any, Callable, Mapping

from shifter.recipes.placement import LEAST_CHUNK, QUICK_CHUNK
from shifter.weights.companions import (DRAFTER, PROJECTOR, DirectoryListing, DrafterFamily, classify, drafter_origin, file_record,
                                        inspect_companion, select_companion)

logger = logging.getLogger(__name__)

ROOMY = 65536       # a context down to which quick prompts are worth more than a longer one
VISION_KEYS = frozenset({"enabled", "projector", "quant", "device_uuid", "load", "residency", "idle_timeout", "max_image_tokens", "precision"})


@dataclass(frozen=True)
class CompanionSupport:
    """What separate files a recipe reads. `check(artifact, companion)` raises ValueError when one does not fit its target."""
    check: Callable[[Any, Any], None]
    drafters: frozenset[str] = frozenset()                      # speculative methods with a file of their own
    embedded: Callable[[Any], frozenset[str]] = lambda artifact: frozenset()    # methods whose weights the target holds
    families: Mapping[str, tuple[DrafterFamily, ...]] = field(default_factory=dict)     # method -> its checkpoints, the preferred first
    # The vision tower of the target family, given the most rows of an image or None. A target without one reads text only.
    tower: Callable[[int | None], Any] | None = None
    # The methods to try where the profile names none, the preferred first, given its speculative settings. () leaves it to the engine.
    automatic: Callable[[Mapping[str, Any]], tuple[str, ...]] = lambda settings: ()
    # The contexts to try where the profile names none and the model runs in VRAM, the longest first. () leaves it to the engine.
    contexts: Callable[[Any], tuple[int, ...]] = lambda artifact: ()


@dataclass(frozen=True)
class LaunchPlan:
    method: str | None              # None: as the profile says
    resident: bool = False          # with experts and KV in VRAM, although the profile permits them elsewhere
    context: int | None = None      # None: as the profile says, or the engine's default
    chunk: int = 0                  # the smallest pieces of a prompt this plan accepts

    def __str__(self):
        parts = [{"none": "ordinary decoding"}.get(self.method, self.method), f"a context of {self.context:,}" if self.context else "",
                 "the model in VRAM" if self.resident else "", f"prompt pieces from {self.chunk:,}" if self.chunk else ""]
        first, *more = filter(None, parts)
        return " with ".join(filter(None, [first, " and ".join(more)]))


class AutomaticChoice:
    """What the profile leaves open of speculative method and context: plans in their order, and why the earlier ones were refused."""

    def __init__(self, plans):
        self.plans, self.at, self.refused = plans, 0, []

    @classmethod
    def of(cls, artifact, profile, support):
        """None where the profile chose both, or the recipe has no preference."""
        settings, memory = profile.get("speculative") or {}, profile.get("memory") or {}
        if support is None:
            return None
        methods = []
        if settings.get("method") in (None, "auto") and not _drafter_choice(settings):
            embedded = support.embedded(artifact)
            methods = [method for method in support.automatic(settings) if method in embedded or method in support.drafters]
        backing = memory.get("backing") or {}
        experts, permitted = backing.get("experts", "auto"), bool(memory.get("ram_limit_gib") or memory.get("ssd_offload"))
        # A drafter must not push a model out of VRAM that fits there with a smaller one, and neither must a long context.
        movable = permitted and experts == "auto"
        held = movable or experts == "device" or experts == "auto" and not permitted
        contexts = support.contexts(artifact) if held and profile.get("context_size", "auto") == "auto" else ()
        if not methods and not contexts:
            return None

        def ladder(method, resident, contexts):
            """A long context with quick prompts, then a shorter one or smaller pieces: a drafter is worth more than either."""
            if not contexts:
                return [LaunchPlan(method, resident)]
            return [LaunchPlan(method, resident, context, chunk) for chunk in (QUICK_CHUNK, LEAST_CHUNK) for context in contexts
                    if chunk < QUICK_CHUNK or context >= ROOMY]

        order = [plan for method in methods or [None] for plan in ladder(method, movable, contexts)]
        if movable:
            order += [LaunchPlan(method) for method in methods or [None]]
        if methods:
            order += ladder("none", False, () if movable else contexts)
        return cls((*order[:-1], replace(order[-1], chunk=0)))      # the last one takes what there is

    @property
    def plan(self):
        return self.plans[self.at]

    @property
    def following(self):
        return self.plans[self.at + 1] if self.at + 1 < len(self.plans) else None

    @property
    def shorter(self):
        """Whether the next plan differs in its context or its prompt pieces only."""
        return self.following is not None and self.following.context is not None and self.following.method == self.plan.method

    def refuse(self, why):
        """Go on to the next plan. False if there is none."""
        if self.following is None:
            return False
        self.refused.append({"plan": str(self.plan), "why": str(why)})
        logger.debug("Automatic choice: no %s: %s", self.plan, why)
        if len(self.refused) == 1:
            logger.info("%s", self._first(why))
        self.at += 1
        return True

    def _first(self, why):
        """Why the preferred plan is not used, for the user; every later reason is in the debug log and the record."""
        plan, needed, available = self.plan, getattr(why, "needed", 0), getattr(why, "available", 0)
        name = {"dflash2": "DFlash2", "mtp": "MTP", "none": "Ordinary decoding", None: "This model"}.get(plan.method, plan.method)
        if plan.context and self.shorter:
            name += f" at {plan.context:,} tokens"
        if needed:
            said = f"{name} needs {needed / 2**30:.1f} GiB. Available {available / 2**30:.1f} GiB."
        elif isinstance(why, (ValueError, LookupError, OSError)) and not self.shorter:
            said = f"{name} is not available: {str(why).rstrip('.')}."
        else:
            said = f"{name} does not fit the GPU memory."
        return said + ("\nChecking smaller contexts" + (" with the preferred drafter." if plan.method not in (None, "none") else ".") if self.shorter else "")

    def outcome(self):
        """(level, text) of what is used instead of the preferred plan; None if that is the one."""
        first, now = self.plans[0], self.plan
        if not self.refused:
            return None
        said = []
        if now.context is None and first.resident:
            pass            # experts leave the GPU, which the summary tells (`offload_notice`)
        elif now.context and now.context != first.context:
            said.append(f"Context adjusted to {now.context:,} tokens to keep all experts on the GPU.")
        if now.method == "none" != first.method:
            return logging.WARNING, "\n".join(["Speculative decoding is off: no drafter can be used.", "Decoding is slower without it.", *said])
        if now.method != first.method:
            said.append(f"Using {'MTP' if now.method == 'mtp' else now.method} speculation instead.")
        return (logging.INFO, "\n".join(said)) if said else None

    def refuse_method(self, why):
        """Go on to the next method: this one cannot run with any context."""
        first = self.at
        while self.shorter:
            self.at += 1
        moved = self.refuse(why)
        if moved:
            self.refused[-1]["plan"] = str(replace(self.plans[first], chunk=0))
        return moved

    def apply(self, profile):
        """The profile with this plan's method and context as if they had been asked for: the engine runs them or refuses them."""
        plan, profile = self.plan, dict(profile)
        if plan.method is not None:
            settings = {**(profile.get("speculative") or {}), "method": plan.method}
            settings.pop("draft_family", None)
            profile["speculative"] = {"method": "none"} if plan.method == "none" else settings
        if plan.context is not None:
            profile["context_size"] = plan.context
            if plan.chunk:
                profile["least_prompt_chunk"] = plan.chunk
        if plan.resident:
            memory = profile.get("memory") or {}
            backing = {name: "device" for name in ("experts", "kv") if (memory.get("backing") or {}).get(name, "auto") == "auto"}
            profile["memory"] = {**memory, "backing": {**(memory.get("backing") or {}), **backing}}
        return profile

    def record(self):
        chosen = {"method": self.plan.method, "context_size": self.plan.context}
        return {**{name: value for name, value in chosen.items() if value is not None}, "refused": list(self.refused)}


def _drafter_choice(settings):
    """Whether the settings choose a drafter file, though perhaps no method."""
    return (settings.get("draft_model") is not None or settings.get("draft_quant") is not None
            or str(settings.get("draft_family") or "auto").lower() != "auto")


@dataclass
class Resolved:
    profile: dict[str, Any]
    files: dict[str, Any] = field(default_factory=dict)         # role -> record of the file
    reasons: dict[str, str] = field(default_factory=dict)       # role -> why there is none
    choice: AutomaticChoice | None = None                       # of what the profile left open

    def record(self):
        chosen = {"automatic": self.choice.record()} if self.choice else {}
        return {"files": self.files, "reasons": self.reasons, **chosen} if self.files or self.reasons or chosen else {}


def support_for(artifact, declarations):
    """The support declared for this artifact, whichever of its recipes will run it."""
    from .contracts import RecipeContext

    context = RecipeContext(artifact, {}, Path())
    entries = {entry for declaration in declarations
               if (entry := getattr(declaration, "companions", None)) and declaration.supports(context)}
    if not entries:
        return None
    if len(entries) > 1:
        raise RuntimeError("recipes of one artifact disagree on its companion files")
    module, symbol = entries.pop().split(":", 1)
    return getattr(import_module(module), symbol)


def _named_file(value, role, method, quant, startup, target, **choice):
    """An explicit choice: a local path, or a repository whose files are listed."""
    from shifter.weights.hub import is_hub_model, list_hub_files, split_variant

    value = str(value)
    if not is_hub_model(value):
        if quant is not None:
            raise ValueError(f"a {method or role} path already names its quantization")
        if choice.get("family") is not None:
            raise ValueError(f"a {method or role} path already names its family")
        path = Path(value).expanduser()
        if not path.is_file():
            raise ValueError(f"{method or role} file does not exist: {path}")
        return path, path.name, {}
    repository, variant = split_variant(value)
    listing = list_hub_files(repository)
    if variant and quant and variant.lower() != str(quant).lower():
        raise ValueError(f"{value} names {variant}, and the settings ask for {quant}")
    name = _only_companion(listing, role, method, variant or quant, target, **choice)
    return listing.acquire(name, startup), name, listing.origin


def _only_companion(listing, role, method, quant, target, families=(), family=None):
    """The user chose the repository, so its files need not be named after this target. If some are, they are meant."""
    bases = {file.base for file in map(classify, listing.names) if file.role == role and method in (None, file.method)}
    own = classify(target.name).base
    if own and any(base == own or base.startswith(own + "-") for base in bases):
        bases = {own}
    for known in families:
        bases = {base.removesuffix(known.name).rstrip("-") if base == known.name or base.endswith("-" + known.name) else base for base in bases}
    if len(bases) != 1:
        raise ValueError(f"{listing.where} has {'no' if not bases else 'more than one model with a'} {method or role} file")
    return select_companion(listing.names, bases.pop() + "-X.gguf", role, method=method, quant=quant, family=family, families=families,
                            where=listing.where)


def _asked_family(settings, method, families):
    """The family that the settings insist on, or None for the recipe's preference."""
    family = settings.pop("draft_family", None)
    if family is None or str(family).lower() == "auto":
        return None
    known = {entry.name: entry for entry in families}
    if method is None:
        raise ValueError("--draft-family selects a separate drafter file; "
                         f"speculative method {settings.get('method') or 'auto'} has none here")
    if (chosen := known.get(str(family).lower())) is None:
        raise ValueError(f"{method} drafter family {family!r} is unknown to this model" + (f"; it reads {', '.join(known)}" if known else ""))
    if (quant := settings.get("draft_quant")) is not None and str(quant).upper() not in chosen.quants:
        raise ValueError(f"{chosen.name} drafters come in {', '.join(chosen.quants)}, not {quant}")
    return chosen.name


def _resolve_drafter(artifact, target, profile, listing, support, resolved, startup, automatic=False):
    settings = dict(profile.get("speculative") or {})
    if settings.get("method") in (None, "auto") and _drafter_choice(settings) and len(support.families) == 1:
        settings["method"], = support.families          # who chooses a drafter wants its method
    method, named = settings.get("method"), settings.get("draft_model")
    embedded = support.embedded(artifact)
    wanted = method if method in support.drafters and method not in embedded else None
    families = support.families.get(wanted, ())
    family = _asked_family(settings, wanted, families)
    quant = settings.pop("draft_quant", None)
    if automatic and families:          # the preferred file only: any other is the user's to choose
        family, quant = families[0].name, families[0].quants[0]
    if method is None and named is None and quant is None and family is None:
        # The recipe's default method is MTP. A model that publishes its MTP weights separately uses that file.
        if "mtp" not in support.drafters or "mtp" in embedded:
            return
        wanted = "mtp"
        if select_companion(listing.names, target.name, DRAFTER, method=wanted, where=listing.where) is None:
            return
        settings["method"] = wanted
    if wanted is None:
        if quant is not None:
            raise ValueError(f"--draft-quant selects a separate drafter file; speculative method {method or 'auto'} has none here")
        if named is None:
            if "draft_family" in (profile.get("speculative") or {}):        # auto, for a method without a file
                resolved.profile["speculative"] = settings
            return
        raise ValueError(f"speculative.draft_model requires speculative.method: {' or '.join(sorted(support.drafters - embedded))}")
    if named is not None:
        path, name, origin = _named_file(named, DRAFTER, wanted, quant, startup, target, families=families, family=family)
    else:
        name = select_companion(listing.names, target.name, DRAFTER, method=wanted, quant=quant, family=family, families=families,
                                where=listing.where)
        if name is None:
            raise ValueError(f"{listing.where} has no {wanted} drafter for {target.name}; name one with --draft-model")
        try:
            path, origin = listing.acquire(name, startup), listing.origin
        except RuntimeError as error:           # the download broke off
            if not automatic:
                raise
            raise LookupError(str(error)) from None
    if Path(path).suffix.lower() == ".gguf":
        support.check(artifact, inspect_companion(path, DRAFTER, wanted))
    origin_family, origin_quant = drafter_origin(path, families)
    if family is not None and origin_family != family:
        raise ValueError(f"{name} holds a {origin_family or 'different'} drafter, not {family}")
    settings["draft_model"] = str(path)
    resolved.profile["speculative"] = settings
    resolved.files[DRAFTER] = {"method": wanted, "family": origin_family, "quant": origin_quant, **file_record(path, name, origin)}


def _resolve_projector(artifact, target, profile, listing, resolved, support, startup):
    settings = dict(profile.get("vision") or {})
    if unknown := settings.keys() - VISION_KEYS:
        raise ValueError("unknown vision settings: " + ", ".join(sorted(unknown)))
    asked = bool(settings.keys() - {"enabled"} or settings.get("enabled"))
    named, quant = settings.get("projector"), settings.pop("quant", None)
    if not settings.get("enabled", asked):          # text only unless a launch asks for images
        if named is not None or quant is not None:
            raise ValueError("vision is disabled, but a projector was named")
        resolved.profile["vision"] = {"enabled": False}
        if support.tower is not None:
            resolved.reasons[PROJECTOR] = "start the server with --mmproj auto to accept images"
        return
    if support.tower is None:
        raise ValueError("this recipe has no vision support")
    try:
        if named is not None:
            path, name, origin = _named_file(named, PROJECTOR, None, quant, startup, target)
        else:
            name = select_companion(listing.names, target.name, PROJECTOR, quant=quant, where=listing.where)
            if name is None:
                raise LookupError(f"{listing.where} has no vision projector for {target.name}")
            path, origin = listing.acquire(name, startup), listing.origin
        support.check(artifact, inspect_companion(path, PROJECTOR))
    except (LookupError, ValueError, RuntimeError, OSError) as error:
        raise ValueError(str(error)) from None
    resolved.profile["vision"] = {**settings, "enabled": True, "projector": str(path)}
    resolved.files[PROJECTOR] = file_record(path, name, origin)


def resolve_companions(artifact, profile, support, target, listing=None, startup=None, choice=None) -> Resolved:
    """`target` is the model file as the launch names it: `artifact.path` may be a cache's blob, whose name is a hash.
    ``choice``: the `AutomaticChoice`, whose present plan is resolved."""
    if choice is not None:
        profile = choice.apply(profile)
    resolved = Resolved(dict(profile), choice=choice)
    if support is None:
        return resolved
    target = Path(target)
    listing = listing if listing is not None else DirectoryListing.beside(target)
    _resolve_drafter(artifact, target, profile, listing, support, resolved, startup, automatic=choice is not None and choice.plan.method is not None)
    _resolve_projector(artifact, target, profile, listing, resolved, support, startup)
    return resolved


def check_replay(expected, resolved):
    """A replayed profile must use the files its plan was made with."""
    for role, identity in dict(expected).items():
        actual = resolved.files.get(role, {}).get("identity")
        if actual != identity:
            raise ValueError(f"prepared deployment used a different {role} file")
