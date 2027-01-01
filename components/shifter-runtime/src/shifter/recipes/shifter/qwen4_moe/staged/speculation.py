"""Qwen4's drafters on a layer split: what each needs, what the engines verify and at what cost, and how each is built."""
from importlib import import_module

from shifter.recipes.drafting import DrafterDeclaration, DrafterNeeds, NativeMtpDrafter
from shifter.recipes.split.model import Drafting, EngineRounds
from shifter.recipes.split.speculation import BACKENDS, VERIFY_ROWS
from shifter.recipes.types.native_runtime import NATIVE
from shifter.runtime.cleanup import Resources

from .. import speculative


def native_recipe(backend):
    """The recipe for one card of a native backend: the windows it takes and what they cost."""
    return import_module(f"shifter.recipes.shifter.qwen4_moe.{backend}").RECIPE


class Qwen4Drafting(Drafting):
    sampled_window = speculative.MOST["mtp"] + 1

    @property
    def trial_depths(self):
        return speculative.TRIAL_DEPTHS

    def resolve(self, profile, config):
        return speculative.resolve(profile, config)

    def declare(self, request, overrides, layers):
        if request.method == "mtp":
            # It continues the last block's hidden streams and keeps its own KV beside the target's.
            return DrafterDeclaration("mtp", DrafterNeeds(max_window=request.depth + 1), dict.fromkeys(BACKENDS),
                                      beside_layer=layers - 1, settings={"head": request.head, "adaptive": request.adaptive is not False,
                                                                              "costs": request.depth_costs_ms})
        from .dflash2 import FEATURES

        return DrafterDeclaration("dflash2", DrafterNeeds(features=FEATURES, max_window=request.depth + 1), dict.fromkeys(BACKENDS),
                                  settings={"draft_model": request.draft_model, "tree": request.tree, "rows": request.rows, "overrides": overrides})

    def rounds(self, backend):
        if backend in NATIVE:
            recipe = native_recipe(backend)
            return EngineRounds(recipe.supplied_rows, recipe.round_costs["dflash2"].pass_rows, "recorded rows folded on commit",
                                recipe.verify_ms, recipe.round_costs, recipe.draft_ms)
        if backend != "sycl":
            raise ValueError(f"no engine for backend {backend}")
        from ..sycl import SyclProgram as program
        from ..sycl_speculation import ROUND_COSTS

        return EngineRounds(program.WIDE_LIMIT, ROUND_COSTS["dflash2"].pass_rows,
                            "accepted rows folded on commit" if program.FOLDS_ROWS else "a snapshot after every row",
                            program.VERIFY_MS, ROUND_COSTS, {"dflash2": program.DFLASH2_MS}, {"mtp": program.MTP_TOKEN_MS})

    def drafter_bytes(self, declaration, artifact, slots):
        if declaration.method != "dflash2":
            return 0
        from .dflash2 import HEAD_ROWS, device_bytes

        rows = declaration.settings["overrides"].get("dflash2_head_rows", HEAD_ROWS)
        return device_bytes(declaration.settings["draft_model"], artifact, slots, rows)

    def block_bytes(self, config, context, slots):
        from .mtp import device_bytes

        return device_bytes(config, context, slots)

    def drafter(self, execution, declaration, card, features, depth, speculation, window):
        stages, links = execution.stages, execution.bridge.stages
        if declaration.method == "dflash2":
            from ..cuda_dflash2 import require_drafter
            from ..dflash2_policy import tuning_from
            from .dflash2 import StagedDflash2Drafter
            from .drafter_host import memory_ledger

            overrides = declaration.settings["overrides"]
            arguments = (depth, declaration.settings["draft_model"], tuning_from(overrides, declaration.settings["tree"], declaration.settings["rows"]), overrides.get("dflash2_head_rows"))
            if card.backend in NATIVE:
                owner = next((stage for stage in reversed(stages) if stage.placement.device_uuid == card.device), None)
                require_drafter(owner and owner.program, overrides, card.backend == "hip" and overrides.get("dflash2_chained", 1))
                from ..cuda_block_drafter import CudaDflash2Drafter

                with Resources() as parts:
                    ledger = speculation["engine"].reserve("drafter", card.device, speculation["bytes"])
                    parts.callback(ledger.close)
                    drafter = CudaDflash2Drafter(owner.program, execution.capacity, features, speculation["model"], *arguments,
                                                 links[stages.index(owner)].lock, bool(overrides.get("dflash2_runtime_q8", 0)), ledger,
                                                 options={"chained": overrides.get("dflash2_chained", 1)} if card.backend == "hip" else None,
                                                 round_ms=speculation["round_ms"])
                    parts.keep()        # the drafter closes its reservation
                return drafter, ledger
            ledger = memory_ledger(card.backend, speculation["bytes"])
            return StagedDflash2Drafter(features, speculation["model"], card.device, execution.capacity, *arguments, ledger=ledger,
                                        backend=card.backend, round_ms=speculation["round_ms"]), ledger
        owner, lock = next((stage, link.lock) for stage, link in zip(stages, links)
                           if stage.placement.first_layer <= declaration.beside_layer < stage.placement.stop_layer)
        if card.backend in NATIVE:
            drafter = NativeMtpDrafter(owner.program, depth, lock)
            drafter.record = owner.diagnostics.drafter_record()     # the stage's own block
            return drafter, None
        from .mtp import StagedMtpDrafter

        return StagedMtpDrafter(owner, depth, max(VERIFY_ROWS, window), lock, declaration.settings["head"],
                                declaration.settings["adaptive"], declaration.settings["costs"] or ()), None
