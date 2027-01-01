"""The shared assignment header (C++) and its reference (Python) must agree on every split."""
import random
import shutil
import subprocess

import pytest

from shifter.recipes.types.memory.assignment import AssignCalibration, assign, cpu_min_misses, decode_quotas

BINARY = shutil.which("shifter_assignment_cost_test")


def cases():
    rng = random.Random(7)
    for _ in range(400):
        c = AssignCalibration(rng.choice((0, 117, 200, 233, rng.randrange(1, 500))), rng.choice((0, 300, 360, 440, rng.randrange(1, 600))),
                              rng.choice((0, 1, 4, 8)), rng.choice((0, 0, 500, 2000)))
        yield c, rng.randrange(0, 40)


def test_reference_properties():
    c = AssignCalibration(200, 360, 8, 0)
    assert assign(c, 0).cpu == 0 and assign(c, 1).cpu == 0           # one miss: staging alone is the floor
    for n in range(1, 60):
        s = assign(c, n)
        assert s.cpu + s.stage == n
        assert s.finish_us <= n * 200
    m = cpu_min_misses(c)
    assert m > 1 and assign(c, m).cpu > 0 and assign(c, m - 1).cpu == 0
    assert cpu_min_misses(AssignCalibration(200, 0, 8, 0)) == 0      # an unmeasured CPU never helps


@pytest.mark.skipif(BINARY is None,
                    reason="build shifter_assignment_cost_test first")
def test_cpp_matches_reference(tmp_path):
    items = list(cases())
    path = tmp_path / "cases.txt"
    path.write_text("\n".join(f"{c.stage_us_per_expert} {c.cpu_us_per_route} {c.cpu_lanes} {c.overlap_us} {n}" for c, n in items) + "\n")
    native = subprocess.run([BINARY, str(path)], check=True, capture_output=True, text=True).stdout.splitlines()
    expected = []
    for c, n in items:
        s = assign(c, n)
        expected.append(f"{s.cpu} {s.stage} {s.finish_us} {s.exposed_us} {cpu_min_misses(c, 256)}")
    assert native == expected


def test_decode_quotas_match_last_arrival():
    owner = AssignCalibration(200, 360, 2, 25)
    peer = AssignCalibration(117, 300, 8, 0)
    for queued in (0, 80, 1500):
        table, peers = decode_quotas(owner, peer, cpu_setup_us=100, peer_setup_us=160,
                                     owner_queue_us=50, peer_queue_us=queued)
        for n in range(1, 9):
            k = (table >> (4 * (n - 1))) & 15
            options = [(50 + n * 200 - 25, 0, False)]
            for j in range(1, n + 1):
                local = 50 + (n - j) * 200 if j < n else 0
                for remote, cost in enumerate((100 + 360 * ((j + 1) // 2), queued + 160 + 117 * j)):
                    options.append((max(local, cost) - 25, j, bool(remote)))
            assert (k, bool(peers & (1 << k))) == min(options)[1:]


def test_decode_quotas_keep_owner_on_tie():
    cost = AssignCalibration(100, 100, 1)
    assert decode_quotas(cost, cost, cpu_setup_us=700, peer_setup_us=700) == (0, 0)
    with pytest.raises(ValueError):
        decode_quotas(cost, cost, cpu_setup_us=-1, peer_setup_us=0)
