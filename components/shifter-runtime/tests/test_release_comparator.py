"""Release checks must distinguish absent results from a passing subset."""
import importlib.util
import json
from pathlib import Path


def test_release_matrix_requires_candidate_rows(tmp_path):
    tool = Path(__file__).resolve().parents[3] / "tools" / "release_check.py"
    spec = importlib.util.spec_from_file_location("release_check", tool)
    release = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(release)
    reference, candidate = (tmp_path / name for name in ("reference", "candidate"))
    for output in (reference, candidate):
        output.mkdir()

    first = {"case": "matched", "key": "model@C1", "hashes": ["token-hash"],
             "tokens": 64, "prompt_tokens": 115}
    extra = {**first, "case": "unsupported-by-p0"}

    def write(output, rows):
        (output / "outputs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        (output / "throughput.json").write_text(
            json.dumps({row["case"]: {row["key"]: 100.0} for row in rows}))

    write(reference, [first])
    write(candidate, [])
    assert release.compare(candidate, reference, 0.05) == 1
    write(candidate, [first, extra])
    assert release.compare(candidate, reference, 0.05) == 1
    assert release.compare(candidate, reference, 0.05, allow_unmatched=[extra["case"]]) == 0
    assert release.compare(candidate, reference, 0.05, cases=[first["case"]]) == 0

    for directory, synchronize in ((reference, True), (candidate, False)):
        (directory / "run.json").write_text(json.dumps({
            first["case"]: {"synchronize_arrivals": synchronize},
        }))
    assert release.compare(candidate, reference, 0.05, cases=[first["case"]]) == 1
