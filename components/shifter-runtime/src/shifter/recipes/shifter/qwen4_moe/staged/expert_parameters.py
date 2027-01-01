"""Which weights of a Qwen4 layer are its routed experts. How they are offloaded is shared: recipes/types/memory/offload.py."""


def expert_planes(reader, layers, tensor_indices, projection_view):
    """Declare the packed tensor planes each Qwen4 routed-expert layer owns, gate weights first."""
    banks, seen = {}, set()
    for layer in layers:
        if not 0 <= layer < reader.config["num_hidden_layers"]:
            raise ValueError("host expert layer is outside the Qwen4 model")
        base = f"model.language_model.layers.{layer}.mlp.experts."
        views = [projection_view(reader, base + name, part=part, expert=0)
                 for name, part in (("gate_up_proj", 0), ("gate_up_proj", 1), ("down_proj", None))]
        indices = tuple(dict.fromkeys(tensor_indices[name] for view in views for name in (view.weights, view.scales)))
        if seen.intersection(indices):
            raise ValueError("shared expert planes cannot be independently placed")
        seen.update(indices)
        banks[layer] = indices
    return banks
