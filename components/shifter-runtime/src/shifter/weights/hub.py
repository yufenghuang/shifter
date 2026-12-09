"""Resolve a serving model argument to a local GGUF."""
from __future__ import annotations

from pathlib import Path, PurePosixPath
import re

from shifter.startup import startup_byte_progress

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


def resolve_hub_file(repository):
    from huggingface_hub import HfApi

    repository, separator, variant = repository.partition(":")
    if separator and not _VARIANT.fullmatch(variant):
        raise ValueError("invalid Hugging Face quantization variant")
    try:
        info = HfApi().model_info(repository)
    except Exception as error:
        raise _hub_error("resolve", repository, error) from None
    files = sorted(entry.rfilename for entry in info.siblings or ()
                   if PurePosixPath(entry.rfilename).suffix.lower() == ".gguf")
    if not files:
        raise ValueError(f"Hugging Face model {repository} has no GGUF file")
    if separator:
        files = [name for name in files if re.search(
            rf"(?:^|[-_.]){re.escape(variant)}$", PurePosixPath(name).stem, re.IGNORECASE)]
        if not files:
            raise ValueError(f"Hugging Face model {repository} has no GGUF matching variant {variant}")
    if len(files) != 1:
        raise ValueError(f"Hugging Face model {repository} has multiple GGUF files: {', '.join(files)}. "
                         "Specify a variant using owner/repository:QUANT or pass a local GGUF path.")
    if not info.sha:
        raise ValueError(f"Hugging Face did not return a revision for {repository}")
    return files[0], info.sha


def acquire_hub_file(repository, filename, revision, startup=None):
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    repository = repository.partition(":")[0]
    args = dict(repo_id=repository, filename=filename, revision=revision)
    cached = try_to_load_from_cache(**args)
    if isinstance(cached, str):
        if startup is not None:
            startup.complete("Already downloaded")
        return Path(cached)

    progress = startup_byte_progress("Downloading")
    if progress is not None:
        from huggingface_hub.utils import tqdm

        class DownloadProgress(tqdm):
            def __init__(self, *args, **kwargs):
                self.downloaded = kwargs.get("initial", 0)
                self.expected = kwargs.get("total")
                kwargs.pop("name", None)
                kwargs["disable"] = True
                super().__init__(*args, **kwargs)
                progress(int(self.downloaded), self.expected)

            def update(self, n=1):
                self.downloaded += n
                progress(int(self.downloaded), self.expected)

        args["tqdm_class"] = DownloadProgress
    try:
        return Path(hf_hub_download(**args))
    except Exception as error:
        raise _hub_error("download", repository, error) from None


def resolve_model_argument(value: str) -> Path:
    if not is_hub_model(value):
        return Path(value).expanduser()
    return acquire_hub_file(value, *resolve_hub_file(value))
