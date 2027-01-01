"""A stage with little VRAM: the search for expert slots that fit ends with a placement or an error, for every backend that uses the shared driver."""
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MIB = 1 << 20


@pytest.fixture(scope="module")
def search(tmp_path_factory):
    program = tmp_path_factory.mktemp("grant") / "grant"
    subprocess.run(["g++", "-std=c++20", "-O1", f"-I{ROOT / 'src'}", str(ROOT / "tests/native/residency_grant.cpp"), "-o", str(program)], check=True)

    def run(*numbers, planes=1):
        done = subprocess.run([program, *map(str, numbers), str(planes)], capture_output=True, text=True, timeout=30)
        assert done.returncode == 0, done.stderr
        return done.stdout.split()
    return run


def test_a_grant_that_fits_is_ranked_once(search):
    assert search(4, MIB, MIB, 64 * MIB, 64 * MIB)[-1] == "1"


def test_pages_much_larger_than_an_expert_still_end_with_a_placement(search):
    """The placement is ranked again with less until its pages fit."""
    out = search(20, MIB // 8, 2 * MIB, 200 * MIB, 40 * MIB)
    assert out[0] == "placed" and int(out[1]) > 0 and int(out[3]) <= 40 * MIB
    # Exactly the spare slots' pages are granted, whatever the grant says: the residents share those pages.
    out = search(20, 3 * MIB, 2 * MIB, 4000 * MIB, 80 * MIB)
    assert out[0] == "placed" and int(out[3]) <= 80 * MIB and int(out[5]) > 1


def test_an_expert_of_several_planes_rounds_each_of_them(search):
    out = search(20, 9 * MIB // 16, 2 * MIB, 400 * MIB, 360 * MIB, planes=9)
    assert out[0] == "placed" and int(out[1]) > 0 and int(out[3]) <= 360 * MIB


def test_a_grant_below_the_spare_slots_is_refused(search):
    """It used to end without a policy that the next line read: a crash at the first prompt of a card with no slots left."""
    assert search(20, MIB, 2 * MIB, 40 * MIB, 38 * MIB)[0] == "refused:"
