"""What a block drafter of a layer split keeps on its card beside its own weights: the output head and the ring of feature rows."""

TAP_LAYERS, TAP_POSITIONS, WIDTH = 5, 4096, 2048
CONTEXT_ROWS = 2048 + 8 + 8          # the drafter's window plus a catch-up step and the block


def host_weights(backend):
    """The weight loader of the engine that runs the block drafter of this backend."""
    if backend != "sycl":
        raise ValueError(f"the block drafter of backend {backend} belongs to its native program")
    from shifter.recipes.shifter.qwen4_moe import sycl_weights

    return sycl_weights


def memory_ledger(backend, limit):
    """A bound on the device memory of a drafter, in the type that engine charges."""
    return host_weights(backend).native_module().HostLedger(limit)


class DrafterHost:
    """The drafter's side: the output head on its GPU, the token embedding rows and the tap ring."""

    def __init__(self, path, device_uuid, ledger=None, backend="sycl"):
        sycl_weights = host_weights(backend)
        self.weights = sycl_weights.PreparedWeights(path, device_uuid, only={"lm_head.weight"}, device_ledger=ledger)
        self.pair_gemvs = backend != "sycl"         # its XMX projections take one sequence
        if backend == "sycl":
            self.weights.device.set_consistent_decode(True, optimized_verifier=True)      # selects the XMX attention
        self.config = self.weights.reader.config
        self._tap_ring = self.weights.device.create_rows_bf16(TAP_LAYERS * TAP_POSITIONS * WIDTH)

    def close(self):
        self._tap_ring = None
        self.weights.close()
