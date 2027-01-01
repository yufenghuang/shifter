"""The shared arbiter driving a native program's caches, with the program replaced by its byte arithmetic."""
import pytest

from shifter.recipes.types.memory.cache_arbitration import AFTER_PROMPT, CacheArbitration
from shifter.runtime.arbitration import ResizeFailed
from shifter.runtime.regions import ResizeRefused

MIB = 1 << 20
CHUNK = 2 * MIB
LIMIT = 12000 * MIB


class FakeProgram:
    """12,000 MiB: 3,000 of weights and workspace, 500 of headroom, the rest for the two caches."""

    def __init__(self, sealed=False):
        self.other, self.headroom = 3000 * MIB, 500 * MIB
        self.cache_bytes, self.history_cache_bytes = 8000 * MIB, 500 * MIB
        self.sealed, self.missed, self.log, self.broken = sealed, 0.0, [], None
        self.error = ResizeRefused("the driver refused")

    @property
    def free(self):
        return LIMIT - self.other - self.cache_bytes - self.history_cache_bytes

    def sample_cache_regions(self, tokens):
        experts = {"current": self.cache_bytes, "minimum": 1000 * MIB, "wanted": 16000 * MIB, "missed": 2.0, "hit": 1.0}
        if self.sealed:
            experts |= {"minimum": self.cache_bytes, "wanted": self.cache_bytes}
        wanted = max(10, min(1600, tokens // 10)) * MIB // CHUNK * CHUNK
        history = {"current": self.history_cache_bytes, "minimum": 10 * MIB, "wanted": wanted,
                   "missed": self.missed if wanted > self.history_cache_bytes else 0.0,
                   "hit": 5.0 if self.missed else 0.0}
        return {"experts": experts, "history": history, "free": self.free, "headroom": self.headroom}

    def settle_cache_regions(self, after_prompt):
        self.log.append(("settle", after_prompt))

    def _resize(self, name, size):
        size = size // CHUNK * CHUNK
        assert size - getattr(self, name) <= self.free, f"{name} grew before the memory was free"
        if self.broken == name:
            raise self.error
        setattr(self, name, size)
        self.log.append((name, size // MIB))
        return size

    def resize_expert_tier(self, size):
        return self._resize("cache_bytes", size)

    def resize_history_cache(self, size):
        return self._resize("history_cache_bytes", size)


def serve(program, caches, tokens, missed):
    """A prompt of ``tokens`` tokens, then enough decode steps for one round after it."""
    caches.admitted(tokens + 100)
    program.missed = missed
    caches.step(tokens, tokens)
    for i in range(AFTER_PROMPT):
        caches.step(1, tokens + i + 1)


def test_a_long_request_takes_expert_memory_and_the_next_short_one_returns_it():
    program = FakeProgram()
    caches = CacheArbitration(program, LIMIT, 512)
    serve(program, caches, 500, 0.0)
    short = program.cache_bytes, program.history_cache_bytes
    assert short[1] < 100 * MIB and short[0] > 8300 * MIB          # the history cache lent what it does not need
    program.log.clear()
    serve(program, caches, 12000, 50.0)
    assert program.history_cache_bytes >= 1200 * MIB and program.cache_bytes < short[0] - 1000 * MIB
    names = [name for name, _ in program.log if name != "settle"]
    assert names.index("cache_bytes") < names.index("history_cache_bytes")      # freed first, then granted
    serve(program, caches, 500, 0.0)
    assert (program.cache_bytes, program.history_cache_bytes) == pytest.approx(short, abs=64 * MIB)
    record = caches.record()
    assert record["disagreements"] == [] and not record["failures"]
    assert {move["reason"] for move in record["moves"]} == {"admission", "prompt"}


def test_equal_requests_move_nothing():
    program = FakeProgram()
    caches = CacheArbitration(program, LIMIT, 512)
    serve(program, caches, 12000, 50.0)
    serve(program, caches, 12000, 50.0)
    moves = len(caches.moves)
    serve(program, caches, 12000, 50.0)
    assert len(caches.moves) == moves


def test_sole_copies_are_never_given_up():
    program = FakeProgram(sealed=True)
    caches = CacheArbitration(program, LIMIT, 512)
    caches.admitted(500)
    held = program.cache_bytes
    # The short request returned history capacity, which nobody else can use here; other memory then takes it.
    program.other += program.free - program.headroom
    serve(program, caches, 12000, 50.0)
    record = caches.record()
    assert program.cache_bytes == held and program.history_cache_bytes < 100 * MIB
    assert record["declined"] >= 1 and record["disagreements"] == []


def test_growth_of_the_rest_of_the_program_displaces_a_cache():
    program = FakeProgram()
    caches = CacheArbitration(program, LIMIT, 512)
    caches.admitted(500)
    before = program.cache_bytes
    program.other += 400 * MIB
    caches.round(500, "decode")
    assert program.cache_bytes <= before - 380 * MIB and program.free >= program.headroom - CHUNK
    assert caches.record()["disagreements"] == []


def test_a_refused_resize_leaves_both_caches_usable():
    program = FakeProgram()
    caches = CacheArbitration(program, LIMIT, 512)
    caches.admitted(500)
    program.broken = "history_cache_bytes"
    serve(program, caches, 12000, 50.0)
    record = caches.record()
    assert record["failures"] and record["disagreements"] == []
    assert program.cache_bytes > 8000 * MIB                          # what it had given came back
    program.broken = None
    for _ in range(10):
        caches.round(12000, "decode")
    assert program.history_cache_bytes >= 1200 * MIB


@pytest.mark.parametrize("cache", ["cache_bytes", "history_cache_bytes"])
def test_a_resize_that_failed_part_way_is_never_tried_again(cache):
    program = FakeProgram()
    caches = CacheArbitration(program, LIMIT, 512)
    caches.admitted(500)
    held = {name: region.account.reserved for name, region in caches.regions.items()}
    program.broken, program.error = cache, OSError("device lost")
    with pytest.raises(ResizeFailed):
        serve(program, caches, 12000, 50.0)
    broken = {"cache_bytes": "experts", "history_cache_bytes": "history"}[cache]
    assert caches.regions[broken].account.reserved >= held[broken]
    program.broken = None
    program.log.clear()
    with pytest.raises(ResizeFailed):
        caches.admitted(500)
    assert not program.log                                          # neither cache was touched


class FakeSyclWeights:
    """The bytes of 20 layers of 256 experts and a history mirror, as the native store counts them."""

    def __init__(self, strict=False, mirror=True):
        self.expert, self.cpu_expert_layers = 3 * MIB // 2, range(20)
        self.expert_bytes = 20 * 256 * self.expert
        self.expert_staging_slots, self.strict_partial = 32, strict
        self.host_qsa_layers = range(5) if mirror else ()
        self.qsa_page_bytes = MIB if mirror else 0
        self.cache_grants = {"experts": 4000 * MIB, "history": 1000 * MIB if mirror else 0}
        self.device, self.reader = self, type("Reader", (), {"config": {"num_experts": 256}})
        self.counters = dict.fromkeys(("residency_hits", "residency_misses", "qsa_gpu_tokens", "qsa_cpu_tokens"), 0)
        self.resized, self.duplicates, self.filled = [], 100, True

    def statistics(self):
        return dict(self.counters)

    def partial_layer_statistics(self):
        return [0, 0, 0, 0, self.duplicates, 0, 0, 0]

    def resize_expert_cache(self, size):
        self.resized.append(("experts", size // MIB))
        return size // (20 * self.expert) * 20 * self.expert if self.filled else 0

    def resize_history_cache(self, pages):
        self.resized.append(("history", pages))


def sycl_caches(**options):
    from shifter.recipes.shifter.qwen4_moe.sycl_cache_regions import SyclCacheRegions

    weights = FakeSyclWeights(**options)
    regions = SyclCacheRegions(weights, slots=4)
    return weights, regions, CacheArbitration(regions, regions.envelope, 8)


@pytest.mark.parametrize("filled", [True, False])
def test_sycl_caches_trade_inside_their_envelope(filled):
    weights, regions, caches = sycl_caches()
    weights.filled = filled
    weights.counters["residency_misses"] = 50000
    caches.admitted(1000)                               # short requests leave most of the mirror unused
    assert regions.pages == 16 and regions.cache_bytes > 4500 * MIB
    weights.counters["residency_hits"] += 1000
    weights.counters["qsa_cpu_tokens"] += 10 ** 9       # long ones read history from RAM all the time
    caches.admitted(16000)
    assert regions.pages > 900 and regions.cache_bytes < 4200 * MIB
    assert regions.cache_bytes + regions.history_cache_bytes <= regions.envelope
    assert {name for name, _ in weights.resized} == {"experts", "history"}
    assert not caches.record()["failures"] and not caches.record()["disagreements"]


def test_a_sycl_expert_leaves_only_if_ram_holds_it():
    weights, regions, caches = sycl_caches(strict=True)
    weights.counters["qsa_cpu_tokens"] = 10 ** 9
    caches.admitted(16000 * 4)
    assert regions.cache_bytes >= (4000 - 30) * MIB - weights.duplicates * weights.expert       # 30 MiB: one expert a layer


def test_an_engine_without_a_history_mirror_has_one_region():
    weights, regions, caches = sycl_caches(mirror=False)
    weights.counters["residency_misses"] = 50000
    caches.admitted(4000)
    caches.admitted(100)
    assert regions.cache_bytes == 4000 * MIB and not weights.resized
