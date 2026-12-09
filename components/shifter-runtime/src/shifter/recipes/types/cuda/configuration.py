"""Settings shared by recipes using the native CUDA execution adapter."""


def native_speculation_settings(profile, *, supports_recurrent_checkpoints=False, supports_adaptive_depth=False):
    spec = profile.get("speculative", {})
    known = {"method", "max_tokens", "mtp_draft_head", "mtp_draft_arithmetic"}
    if supports_adaptive_depth:
        known |= {"adaptive_depth", "depth_costs_ms"}
    if unknown := spec.keys() - known:
        raise ValueError("unsupported native speculative settings: " + ", ".join(sorted(unknown)))
    if "adaptive_depth" in spec and not isinstance(spec["adaptive_depth"], bool):
        raise ValueError("speculative.adaptive_depth must be true or false")
    costs = spec.get("depth_costs_ms")
    if costs is not None and (not isinstance(costs, list) or len(costs) != 5 or any(
            isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0 for value in costs)):
        raise ValueError("speculative.depth_costs_ms must list five positive millisecond costs")
    method = spec.get("method", "mtp")
    if method in (None, "none") and any(
        spec.get(name) is not None for name in ("max_tokens", "mtp_draft_head", "mtp_draft_arithmetic")
    ):
        raise ValueError("speculative decoding settings require an enabled method")
    if not supports_recurrent_checkpoints and any(profile.get("recurrent_checkpoints", {}).values()):
        raise ValueError("native CUDA serving does not expose recurrent state snapshots")
    return {**spec, "method": method}
