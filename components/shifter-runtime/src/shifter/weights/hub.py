"""Resolve a serving model argument to a local GGUF, and list the files published beside it."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import re

from shifter.startup import startup_byte_progress, startup_cached

from .companions import DRAFTER, PROJECTOR, classify, select_target

_REPO_ID = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_VARIANT = re.compile(r"[A-Za-z0-9_]+")


def is_hub_model(value: str) -> bool:
    repository, separator, variant = value.partition(":")
    if separator and not _VARIANT.fullmatch(variant):
        return False
    path = Path(value).expanduser()
    return (bool(_REPO_ID.fullmatch(repository)) and not path.exists()
            and not value.startswith(("./", "../")) and path.suffix.lower() != ".gguf")


def _hub_error(action, repository, error):
    # Transport exceptions can contain signed CDN URLs or authorization data.
    status = getattr(getattr(error, "response", None), "status_code", None)
    detail = f"HTTP {status}" if status else type(error).__name__
    return RuntimeError(f"Could not {action} Hugging Face model {repository} ({detail})")


@dataclass(frozen=True)
class HubListing:
    """The GGUF files of one revision of a repository: every file of a launch comes from the same one."""
    repository: str
    revision: str
    names: tuple[str, ...]

    @property
    def where(self):
        return f"Hugging Face model {self.repository}"

    @property
    def origin(self):
        return {"repository": self.repository, "revision": self.revision}

    def acquire(self, name, startup=None):
        return acquire_hub_file(self.repository, name, self.revision, startup)


def _gguf_names(names):
    return tuple(sorted(name for name in names if PurePosixPath(name).suffix.lower() == ".gguf"))


def _cached_listing(repository):
    """The files of the revision this computer last resolved, for a launch without the network."""
    from huggingface_hub import constants
    from huggingface_hub.file_download import repo_folder_name

    folder = Path(constants.HF_HUB_CACHE) / repo_folder_name(repo_id=repository, repo_type="model")
    try:
        revision = (folder / "refs" / "main").read_text().strip()
    except OSError:
        return None
    snapshot = folder / "snapshots" / revision
    names = _gguf_names(path.relative_to(snapshot).as_posix() for path in snapshot.rglob("*") if path.is_file())
    return HubListing(repository, revision, names) if names else None


def _unreachable(error):
    """The hub could not be asked, as opposed to: it answered with a refusal."""
    return getattr(getattr(error, "response", None), "status_code", None) is None


def list_hub_files(repository) -> HubListing:
    from huggingface_hub import HfApi

    repository = repository.partition(":")[0]
    try:
        info = HfApi().model_info(repository)
    except Exception as error:
        cached = _cached_listing(repository) if _unreachable(error) else None
        if cached is None:
            raise _hub_error("resolve", repository, error) from None
        return cached
    if not info.sha:
        raise ValueError(f"Hugging Face did not return a revision for {repository}")
    return HubListing(repository, info.sha, _gguf_names(entry.rfilename for entry in info.siblings or ()))


def split_variant(model):
    repository, separator, variant = model.partition(":")
    if separator and not _VARIANT.fullmatch(variant):
        raise ValueError("invalid Hugging Face quantization variant")
    return repository, variant if separator else None


def resolve_hub_file(model):
    """The target file of `owner/repository[:QUANT]` and its revision."""
    repository, variant = split_variant(model)
    listing = list_hub_files(repository)
    return select_target(listing.names, variant, where=listing.where), listing.revision


def acquire_hub_file(repository, filename, revision, startup=None):
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    repository = repository.partition(":")[0]
    args = dict(repo_id=repository, filename=filename, revision=revision)
    cached = try_to_load_from_cache(**args)
    what = {DRAFTER: "drafter", PROJECTOR: "vision"}.get(classify(filename).role, "model")
    if isinstance(cached, str):
        startup_cached(what)
        return Path(cached)

    progress = startup_byte_progress(f"Downloading the {what}", row=what.capitalize())
    if progress is not None:
        from huggingface_hub.utils import tqdm

        seen = {"bytes": 0, "whole": None}      # of the file: the library may count what arrives and what is written in a bar each

        class DownloadProgress(tqdm):
            def __init__(self, *args, **kwargs):
                self.downloaded = kwargs.get("initial") or 0
                seen["whole"] = max(seen["whole"] or 0, kwargs.get("total") or 0) or None
                kwargs.pop("name", None)
                kwargs["disable"] = True
                super().__init__(*args, **kwargs)
                self.tell()

            def update(self, n=1):
                self.downloaded += n
                if self.downloaded > seen["bytes"]:
                    self.tell()

            def tell(self):
                seen["bytes"] = max(seen["bytes"], int(self.downloaded))
                progress(seen["bytes"], seen["whole"])

        args["tqdm_class"] = DownloadProgress
    try:
        return Path(hf_hub_download(**args))
    except Exception as error:
        raise _hub_error("download", repository, error) from None


def resolve_model_argument(value: str) -> Path:
    if not is_hub_model(value):
        return Path(value).expanduser()
    return acquire_hub_file(value, *resolve_hub_file(value))
