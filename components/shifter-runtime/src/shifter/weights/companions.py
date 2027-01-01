"""Which file of a repository or directory plays which part of a model: the target, a speculative drafter, or the
vision projector.

A listing (`HubListing`, `DirectoryListing`) names the files next to a target without reading them. `select_target` and
`select_companion` choose by role first and by quantization second, so a drafter is never served as a target. A chosen file
is read by `inspect_companion`, which returns its metadata and tensor directory; whether it fits the target is the recipe's
decision (`RecipeDeclaration.companions`). Nothing here allocates device memory or knows a model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path, PurePosixPath
import re
from typing import Any, Mapping

TARGET, DRAFTER, PROJECTOR = "target", "drafter", "projector"
# What separate files are for: the first word of their names, as llama.cpp and the published repositories spell them.
_PREFIXES = (("mmproj", PROJECTOR, None), ("dflash2", DRAFTER, "dflash2"), ("dflash", DRAFTER, "dflash2"),
             ("mtp", DRAFTER, "mtp"))
_ARCHITECTURES = {"clip": (PROJECTOR, None), "dflash": (DRAFTER, "dflash2")}
# The published default where a role has several quantizations and the request names none.
_PREFERRED = {PROJECTOR: ("BF16",), DRAFTER: ("SQ4",)}
_SEPARATORS = "-_."


@dataclass(frozen=True)
class NamedFile:
    name: str                       # as the listing spells it
    role: str
    method: str | None              # of a drafter: the speculative method that reads it
    base: str                       # the model it belongs to, lower case, without role and quantization
    quant: str


@dataclass(frozen=True)
class DrafterFamily:
    """Drafter checkpoints of one origin, which a recipe declares. Files are named METHOD-MODEL-FAMILY-QUANT.gguf."""
    name: str                           # lower case, as settings and file names spell it
    quants: tuple[str, ...]             # what it is published in, the preferred one first
    titles: tuple[str, ...] = ()        # `general.name` of its files


def classify(name) -> NamedFile:
    stem = PurePosixPath(str(name)).stem
    role, method, rest = TARGET, None, stem
    for prefix, a_role, a_method in _PREFIXES:
        tail = stem[len(prefix):]
        if stem.lower().startswith(prefix) and (not tail or tail[0] in _SEPARATORS):
            role, method, rest = a_role, a_method, tail.lstrip(_SEPARATORS)
            break
    base, _, quant = rest.rpartition("-")
    return NamedFile(str(name), role, method, base.lower(), quant)


def _has_quant(file, quant):
    return re.search(rf"(?:^|[-_.]){re.escape(quant)}$", PurePosixPath(file.name).stem, re.IGNORECASE) is not None


def _names(files):
    return ", ".join(file.name for file in files)


def select_target(names, variant=None, *, where="the model") -> str:
    """The one target of a listing, or the one whose name ends in `variant`."""
    files = [classify(name) for name in sorted(names)]
    if not files:
        raise ValueError(f"{where} has no GGUF file")
    targets = [file for file in files if file.role == TARGET]
    if not targets:
        raise ValueError(f"{where} has only companion files: {_names(files)}")
    if variant is not None:
        named, targets = targets, [file for file in targets if _has_quant(file, variant)]
        if not targets:
            raise ValueError(f"{where} has no GGUF matching variant {variant}; available: {_names(named)}")
    if len(targets) != 1:
        raise ValueError(f"{where} has multiple GGUF files: {_names(targets)}. "
                         "Specify a variant using owner/repository:QUANT or pass a local GGUF path.")
    return targets[0].name


def _named_family(file, families):
    return next((known for known in families if file.base == known.name or file.base.endswith("-" + known.name)), None)


def select_companion(names, target, role, *, method=None, quant=None, family=None, families=(), where="the model") -> str | None:
    """The file of `role` that belongs to `target`, or None. A family or quantization that was asked for must exist. Of several `families`
    the first one that is there is taken, and of its files the quantization that it prefers."""
    base = classify(target).base
    files = [file for file in map(classify, sorted(names)) if file.role == role and method in (None, file.method)]
    # A directory may hold several models. A name without a model ("mmproj-BF16.gguf") belongs to whatever is beside it.
    files = [file for file in files if not file.base or (base and (file.base == base or file.base.startswith(base + "-")))]
    named = files
    if family is not None:
        files = [file for file in files if (known := _named_family(file, families)) and known.name == family]
    if quant is not None:
        files = [file for file in files if _has_quant(file, quant)]
    if not files and (family is not None or quant is not None):
        have = f"; available: {_names(named)}" if named else ""
        raise ValueError(f"{where} has no {f'{family} ' if family else ''}{method or role} file{f' in {quant}' if quant else ''}{have}")
    kind = None
    for known in families:
        if chosen := [file for file in files if _named_family(file, (known,))]:
            kind, files = known, chosen
            break
    if quant is None and len(files) > 1:
        for preferred in kind.quants if kind else _PREFERRED.get(role, ()):
            if chosen := [file for file in files if _has_quant(file, preferred)]:
                files = chosen
                break
    if len(files) > 1:
        raise ValueError(f"{where} has several {method or role} files for {PurePosixPath(target).name}: {_names(files)}. "
                         "Name one of them.")
    return files[0].name if files else None


@dataclass(frozen=True)
class DirectoryListing:
    """The GGUF files beside a local target."""
    directory: Path
    names: tuple[str, ...]
    origin: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def beside(cls, target):
        directory = Path(target).expanduser().absolute().parent     # not resolved: a cache's link has siblings, its blob has none
        try:
            names = tuple(sorted(entry.name for entry in directory.iterdir() if entry.suffix.lower() == ".gguf"))
        except OSError:
            names = ()
        return cls(directory, names)

    @property
    def where(self):
        return str(self.directory)

    def acquire(self, name, startup=None):
        return self.directory / name


@dataclass(frozen=True)
class Companion:
    """The header of a companion file: enough to accept or refuse it before anything is allocated."""
    path: Path
    role: str
    method: str | None
    metadata: Mapping[str, Any]
    tensors: Mapping[str, Any]      # name -> weights.gguf.Tensor, with offsets in the file

    @property
    def nbytes(self):
        return sum(tensor.nbytes for tensor in self.tensors.values())


@lru_cache(maxsize=8)
def _header(path, identity):
    """(metadata, tensors) of a companion file, parsed once a file: one load asks for it several times."""
    from .gguf import Directory

    with path.open("rb") as file:
        directory = Directory(file)
        metadata = {name: directory.value(kind) for name, kind in directory.fields()}
        return metadata, directory.tensors(_TYPES, metadata.get("general.alignment", 32))


def inspect_companion(path, role=None, method=None) -> Companion:
    """Read a companion's header. Its metadata decide its role; a contradiction with what was asked for is an error."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise ValueError(f"{method or role or 'companion'} file does not exist: {path}")
    try:
        status = path.stat()
        metadata, tensors = _header(path.resolve(), (status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns,
                                                     status.st_ctime_ns))
    except ValueError as error:
        raise ValueError(f"{path.name} is not a readable GGUF companion: {error}") from None
    named = classify(path.name)
    declared = _ARCHITECTURES.get(metadata.get("general.architecture"))
    a_role, a_method = declared or (named.role, named.method)
    if a_role == TARGET:
        raise ValueError(f"{path.name} is a model, not a {method or role or 'companion'} file")
    if role not in (None, a_role) or (method is not None and a_method not in (None, method)):
        raise ValueError(f"{path.name} is a {a_method or a_role} file, not a {method or role} file")
    return Companion(path, a_role, a_method, metadata, tensors)


def drafter_origin(path, families):
    """(family, quantization) of a drafter file, by what it says of itself and else by its name; None for what neither tells."""
    path = Path(path)
    file = classify(path.name)
    named, titled, quant = _named_family(file, families), None, file.quant if file.role == DRAFTER else ""
    if path.suffix.lower() == ".gguf":
        metadata = inspect_companion(path).metadata
        title = str(metadata.get("general.name", "")).lower()
        titled = next((known for known in families if title in (known.name, *map(str.lower, known.titles))), None)
        quant = str(metadata.get("shifter.tier", "")).rpartition("-")[2] or quant
    if named and titled and named != titled:
        raise ValueError(f"{path.name} is named after {named.name}, but holds a {titled.name} drafter")
    known = titled or named
    return known.name if known else None, quant or None


_TYPES = {0: (1, 4), 1: (1, 2), 24: (1, 1), 26: (1, 4), 30: (1, 2)}     # F32, F16, I8, I32, BF16


def file_record(path, name=None, origin=None):
    """What a plan, an export and a replay say about a resolved file."""
    from .identity import artifact_identity

    path = Path(path).expanduser().absolute()
    return {"path": str(path), "name": name or path.name, "bytes": path.stat().st_size,
            "identity": artifact_identity(path), **dict(origin or {})}
