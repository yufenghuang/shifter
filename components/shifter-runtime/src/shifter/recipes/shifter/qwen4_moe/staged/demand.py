"""What each Qwen4 layer needs, for an automatic layer split. What an engine needs beside the layers, the engine declares (`stage_needs`)."""

import re

from shifter.recipes.placement import GIB, LayerDemand
from shifter.recipes.staged_speculation import host_score_bytes

from ..weight_layout import plan_weights, projection_view, sequence_slot_bytes
from .expert_parameters import expert_planes


def first_layers(config):
    """How many layers the first stage must hold, and why."""
    layer = max(config.get("ple_layer_ids", (0,)))
    return layer, f"layer {layer} reads the Engram table, which is looked up on the input stage"


def layer_sizes(context, settings):
    """The model's own sizes, whatever engine runs a layer. From the file's directory alone."""
    from shifter.weights.adapters.ggml_qwen4 import reader_for

    slots, size, declaration, supplied = settings.slots, settings.context, settings.declaration, settings.supplied
    drafter, own_state = 0, 0
    if declaration is not None:
        from .bindings import MODEL

        drafter = MODEL.drafting.drafter_bytes(declaration, context.artifact.path, slots)
    beside = declaration is not None and declaration.beside_layer is not None
    reader = reader_for(context.artifact.path)
    try:
        config = reader.config
        layers = config["num_hidden_layers"]
        tensors = plan_weights(reader, False).tensors
        if beside:              # a drafter that shares the target's last layer brings its weights and one layer of state
            own_state = (sum(t.nbytes for _, t in plan_weights(reader, True).tensors) - sum(t.nbytes for _, t in tensors)
                         + slots * sequence_slot_bytes(config, size, 2048, owned=(layers - 1,)))
        indices = {name: index for index, (name, _) in enumerate(tensors)}
        banks = expert_planes(reader, range(layers), indices, projection_view)
        planes = tuple(tuple(tensors[i][1].nbytes for i in banks[layer]) for layer in range(layers))
        experts = [sum(sizes) for sizes in planes]
        weights, shared = [0] * layers, 0
        for name, tensor in tensors:
            block = re.match(r"blk\.(\d+)\.", name)
            if block:
                weights[int(block[1])] += tensor.nbytes
            else:
                shared += tensor.nbytes
    finally:
        close = getattr(reader, "close", None)
        if close:
            close()
    host = (0,) * layers
    if context.profile.get("memory", {}).get("backing", {}).get("kv") == "ram":
        host = tuple(slots * (sequence_slot_bytes(config, size, 2048, owned=(layer,))
                              - sequence_slot_bytes(config, size, 2048, owned=(layer,), host_qsa=range(layers))) for layer in range(layers))
    scores = host_score_bytes(slots, declaration.needs.max_window if declaration else 1, config["vocab_size"],
                              supplied) if declaration or supplied else 0
    first, _ = first_layers(config)
    return planes, LayerDemand(
        fixed=tuple(weight - expert for weight, expert in zip(weights, experts)),
        experts=tuple(experts), last=own_state, drafter=drafter,
        last_backends=tuple(engine for engine in ("cuda", "hip", "sycl")
                            if declaration.executors.get(engine, "none") is None) if beside else None,
        every=shared,                       # every stage loads the head today
        cache=GIB, first_layers=max(1, first),
        # Two stages with MTP and 0.3 GiB of KV in RAM served with 2,622 MiB beside their pools (peak 2,203), and failed with 2,441.
        host_per_stage=GIB + (GIB // 8 if declaration else 0),
        host_resident=640 << 20,            # with every expert in VRAM: at most 619 MiB beside the KV, measured with MTP
        host_last={"sycl": scores},        # CUDA verifies into rows on its card
        host=host)
