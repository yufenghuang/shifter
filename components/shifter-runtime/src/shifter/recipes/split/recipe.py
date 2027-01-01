"""The recipe of a layer split, whatever the model."""
from dataclasses import replace


class LayerSplitRecipe:
    runtime_type = "layer-split"
    priority = 10
    supports_resource_limits = True

    def __init__(self, id, architecture, artifact_format, load_model):
        self.id, self.architecture, self.artifact_format, self._load, self._model = id, architecture, artifact_format, load_model, None

    @property
    def model(self):
        """The `SplitModel`. Its engines' recipes load when the first split needs them."""
        if self._model is None:
            self._model = self._load()
        return self._model

    def supports(self, context):
        artifact = context.artifact
        return artifact.architecture == self.architecture and artifact.metadata.get("artifact_format") == self.artifact_format

    def layer_demand(self, context):
        """The layers' demand with what each engine of this machine declares for its stages."""
        from .resolve import layer_demand

        return layer_demand(self.model, context)

    def layer_sizes(self, context):
        """The demand of the layers alone, without what the engines add: enough to share out RAM."""
        from .resolve import split_settings

        return self.model.layer_sizes(context, split_settings(self.model, context))[1]

    def resolve(self, context):
        from .resolve import resolve_split

        if not self.supports(context):
            raise ValueError(f"{self.id} does not support this artifact")
        if context.profile.get("layer_split") is None:
            raise ValueError(f"{self.id} needs a layer_split")
        return resolve_split(self, context)

    def prepare(self, plan):
        import logging

        from shifter.recipes.types.memory.planner import CapacityError

        from .prepare import prepare_split

        try:
            prepared = prepare_split(plan)
        except CapacityError as error:          # everything it had made is closed again
            lower = plan.configuration.get("lower_placement")
            if lower is None:
                raise
            logging.getLogger(__name__).warning("Placement refused, trying the next | experts in VRAM | %s", error)
            kept = {key: plan.configuration[key] for key in ("host_ledger",) if key in plan.configuration}
            plan = lower()
            plan = replace(plan, configuration={**plan.configuration, **kept, "lower_placement": None})
            prepared = prepare_split(plan)
        prepared.plan = plan            # the one that runs, for the records
        return prepared
