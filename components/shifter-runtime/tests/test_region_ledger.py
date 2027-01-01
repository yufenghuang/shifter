"""What the regions of a card promise each other, on a simulated card: every budget, page rounding, allocation order and resize, for every backend."""
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ledger(tmp_path_factory):
    return built(tmp_path_factory, "region_ledger")


@pytest.fixture(scope="module")
def charge(tmp_path_factory):
    return built(tmp_path_factory, "region_charge")


def built(tmp_path_factory, name):
    program = tmp_path_factory.mktemp(name) / name
    subprocess.run(["g++", "-std=c++20", "-O1", "-Wall", "-Werror", "-fsanitize=address,undefined", "-pthread", f"-I{ROOT / 'src'}",
                    str(ROOT / f"tests/native/{name}.cpp"), "-o", str(program)], check=True)
    return program


@pytest.mark.parametrize("seed", range(4))
def test_two_programs_on_a_card_agree_on_every_byte(charge, seed):
    """Failed allocations, repeated returns, loans, buffers that change their region, and two programs that want the last bytes."""
    done = subprocess.run([charge, str(seed), "80"], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("seed", range(4))
def test_no_order_of_allocations_and_resizes_breaks_a_promise(ledger, seed):
    done = subprocess.run([ledger, str(seed), "400"], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr


def test_an_incomplete_declaration_is_named_when_the_recipe_is_loaded(caplog):
    from types import SimpleNamespace

    from shifter.recipes.types.memory.planner import report_undeclared
    region = {"peak": 100 << 20, "undeclared": 0}
    budget = SimpleNamespace(regions={"index": region, "drafter": region | {"undeclared": (3 << 20) + 1}},
                             reconcile=lambda: {"unassigned": 5 << 20, "unbalanced": 0})
    with caplog.at_level("DEBUG"):
        report_undeclared(budget)
        assert "drafter took 4 MiB more than the 100 MiB it declared" in caplog.text and "index" not in caplog.text
        assert "5 MiB of GPU memory belong to no declared region" in caplog.text
        budget.reconcile = lambda: {"unassigned": 0, "unbalanced": 1}
        report_undeclared(budget)
        assert "never charged" in caplog.text
        report_undeclared(None)
