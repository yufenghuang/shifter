"""What a profile asks of speculation, resolved the same way for every engine and every split.

`resolve` keeps apart what the profile left out, left to the engine ("auto") and asked for. Something asked for is done or refused before
anything is loaded. An automatic choice falls back to ordinary decoding, with the reason in the log.
"""
import logging
from pathlib import Path

from shifter.recipes.drafting import DraftRequest
from shifter.recipes.proposals import WindowRequest
from shifter.recipes.types.cuda.configuration import native_speculation_settings

logger = logging.getLogger(__name__)

MOST = {"mtp": 8, "dflash2": 7}         # proposals of one round
DEPTH = {"mtp": 3, "dflash2": 7}        # where the profile names none
BRANCHES = {"mtp": False, "dflash2": True}      # whether the drafter offers several candidates for a guess, of which draft trees are made
TRIAL_DEPTHS = (2, 3)                   # MTP lengths compared by measured throughput where nobody measured the rounds of several sequences
HEADS = ("auto", "full", "optimized")   # of the MTP block: the engine's choice, every token, or the frequent ones


def resolve(profile, config, *, most=MOST):
    """``config``: of the target model. ``most``: the engine's longest drafts by method."""
    settings = profile.get("speculative", {})
    method = settings.get("method")
    asked = method not in (None, "auto")
    if method == "dflash2":
        if unknown := settings.keys() - {"method", "draft_model", "max_tokens", "draft_tree", "verify_width", "adaptive_depth"}:
            raise ValueError("unsupported DFlash2 settings: " + ", ".join(sorted(unknown)))
        draft_model = settings.get("draft_model")
        if not isinstance(draft_model, (str, Path)) or not Path(draft_model).is_file():
            raise ValueError("speculative.draft_model must name the DFlash2 weights file")
        windows = _windows(settings, method, most)
        return DraftRequest(method, windows.depth, draft_model=str(draft_model), requested=True, tree=windows.tree, rows=windows.rows)
    if settings.get("draft_model") is not None:
        raise ValueError("speculative.draft_model requires speculative.method: dflash2")
    if method == "none" and (idle := settings.keys() & {"draft_tree", "verify_width"}):
        raise ValueError(f"speculative.{min(idle)} needs a drafter, and speculative.method is none")
    windows = None if method == "none" else _windows(settings, "mtp", most)
    settings = {key: value for key, value in settings.items() if key not in ("draft_tree", "verify_width") and (key, value) != ("method", "auto")}
    settings = native_speculation_settings({**profile, "speculative": settings}, supports_recurrent_checkpoints=True, adaptive_widths=4)
    if settings["method"] in (None, "none"):
        return DraftRequest(requested=method == "none")
    if settings["method"] != "mtp":
        raise ValueError("Qwen4 speculates with MTP or DFlash2, or decodes in the ordinary way")
    if settings.get("mtp_draft_arithmetic") is not None:
        raise ValueError("Qwen4 does not take speculative.mtp_draft_arithmetic")
    head = settings.get("mtp_draft_head") or "auto"
    if head not in HEADS:
        raise ValueError("speculative.mtp_draft_head must be " + ", ".join(HEADS))
    if not config.get("mtp_draft_layers", 0):
        if asked:
            raise ValueError("speculative.method: mtp needs the target's MTP draft weights, which this file does not have")
        logger.info("Ordinary decoding: the file has no MTP draft weights")
        return DraftRequest()
    # One guess after another: a round of a fixed width drafts no more than it verifies.
    return DraftRequest("mtp", windows.rows - 1 if windows.rows else windows.depth, head, adaptive=False if windows.rows else settings.get("adaptive_depth"),
                       depth_costs_ms=tuple(float(value) for value in settings.get("depth_costs_ms") or ()), requested=asked, tree=windows.tree, rows=windows.rows)


def _windows(settings, method, most):
    return WindowRequest.of(settings, branches=BRANCHES[method], usual=DEPTH[method], most=most[method],
                            drafter="the MTP block of this model" if method == "mtp" else "DFlash2")
