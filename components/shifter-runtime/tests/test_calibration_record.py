from shifter.recipes.types.memory.offload import offload_parameters
from shifter.recipes.types.host.calibration import FALLBACK, HEAT_ONE, RECORDS, calibration, hysteresis


def test_queue_pairs_are_used_only_where_measured_faster():
    assert RECORDS["nvidia"].concurrent_queues and RECORDS["intel"].concurrent_queues
    assert not RECORDS["amd"].concurrent_queues          # the R9700 duplexes better on one queue
    assert not FALLBACK.concurrent_queues and not FALLBACK.sparse_pool


def test_hysteresis_is_the_swap_to_miss_ratio_plus_a_route():
    for primary, record in RECORDS.items():
        assert HEAT_ONE < hysteresis(record) <= 4 * HEAT_ONE, primary
    assert hysteresis(calibration("amd")) == 2 * HEAT_ONE
    assert hysteresis(calibration("nobody")) > hysteresis(calibration("amd"))   # slower swaps ask for more gain


def test_profile_override_wins_over_the_record():
    profile = {"dev_overrides": {"expert_hysteresis": 123}}
    assert offload_parameters("amd", profile).hysteresis == 123
    assert offload_parameters("amd", {}).hysteresis == hysteresis(calibration("amd"))
