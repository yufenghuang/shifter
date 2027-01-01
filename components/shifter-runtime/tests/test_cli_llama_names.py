"""The names of llama.cpp give the same configuration as Shifter's own, and options for several GPUs say what they need."""
import pytest

from shifter import cli
from shifter.cli import _launch_configuration, parser


def configuration(*args):
    profiles, server = _launch_configuration(parser().parse_args(["serve", *args]))
    return [profile.model_dump(exclude_unset=True) for profile in profiles], server.model_dump()


def refused(capsys, *args):
    """What the user reads."""
    with pytest.raises((SystemExit, ValueError)) as error:
        configuration(*args)
    return capsys.readouterr().err.strip().splitlines()[-1] if error.type is SystemExit else str(error.value)


@pytest.mark.parametrize("theirs,ours", [
    (("-c", "8192"), ("--context-size", "8192")), (("--ctx-size", "8192"), ("--context-size", "8192")),
    (("--temp", "0"), ("--temperature", "0")), (("-s", "0"), ("--seed", "0")),
    (("-dev", "hip:0"), ("--device", "hip:0")), (("-dev", "hip:0,cuda:0"), ("--device", "hip:0,cuda:0")),
    (("--spec-type", "draft-dflash2"), ("--speculative", "dflash2")), (("--spec-type", "draft-mtp"), ("--speculative", "mtp")),
    (("-md", "d.gguf"), ("--draft-model", "d.gguf")), (("--model-draft", "d.gguf"), ("--draft-model", "d.gguf")),
    (("--spec-draft-model", "d.gguf"), ("--draft-model", "d.gguf")),
    (("-mm", "p.gguf"), ("--mmproj", "p.gguf")), (("-mmdev", "cuda:1"), ("--vision-device", "cuda:1")),
    (("--mmproj-device", "cuda:1"), ("--vision-device", "cuda:1")),
    (("-a", "name"), ("--served-model-name", "name")), (("--alias", "name"), ("--served-model-name", "name")),
    (("-b", "2048"), ("--max-batch-tokens", "2048")), (("--batch-size", "2048"), ("--max-batch-tokens", "2048")),
    (("-ub", "512"), ("--prefill-chunk-size", "512")), (("--ubatch-size", "512"), ("--prefill-chunk-size", "512")),
    (("-ts", "4,3", "-dev", "cuda:0,hip:0"), ("--tensor-split", "4,3", "--device", "cuda:0,hip:0")),
])
def test_both_spellings_give_one_configuration(theirs, ours):
    assert configuration("m.gguf", *theirs) == configuration("m.gguf", *ours) != configuration("m.gguf")


@pytest.mark.parametrize("option", ["-hf", "-hfr", "--hf-repo"])
def test_a_repository_and_the_whole_example(option):
    theirs = configuration(option, "owner/qwen4-gguf:SQ3_K_XL", "-c", "32768", "-np", "4", "--spec-type", "draft-dflash2", "--draft-quant", "SQ4",
                           "--temp", "0.6", "--port", "8080")
    ours = configuration("owner/qwen4-gguf:SQ3_K_XL", "--context-size", "32768", "--parallel", "4", "--speculative", "dflash2", "--draft-quant", "SQ4",
                         "--temperature", "0.6", "--port", "8080")
    assert theirs == ours


def test_conflicts_name_both_spellings(capsys):
    assert "-c and --context-size are the same setting" in refused(capsys, "m.gguf", "-c", "8192", "--context-size", "4096")
    assert "-hf and -m are the same setting" in refused(capsys, "-hf", "a/b", "-m", "x.gguf")
    assert "--temp is given twice" in refused(capsys, "m.gguf", "--temp", "0", "--temp", "1")
    assert "mutually exclusive" in refused(capsys, "m.gguf", "-hf", "a/b")
    assert "a file goes to -m" in refused(capsys, "-hf", "./m.gguf")
    assert "--no-mmproj" in refused(capsys, "m.gguf", "-mm", "p.gguf", "--no-mmproj")
    assert "one name" in refused(capsys, "m.gguf", "-a", "one,two")
    assert "positive integer" in refused(capsys, "m.gguf", "-c", "0")
    assert "invalid choice" in refused(capsys, "m.gguf", "--spec-type", "draft-simple")
    assert "only server overrides" in refused(capsys, "--profile", "p.yaml", "-c", "100")


@pytest.mark.parametrize("args,instead", [(("-ngl", "99"), "--vram-limit-gib"), (("--split-mode", "row"), "whole layers"), (("-ctk", "q8_0"), "--kv-cache-dtype")])
def test_what_shifter_does_otherwise_is_explained(args, instead, capsys):
    assert instead in refused(capsys, "m.gguf", *args)


def test_devices_are_listed_without_a_model(monkeypatch):
    called = []
    monkeypatch.setattr(cli, "_devices", lambda _: called.append(1) or 0)
    with pytest.raises(SystemExit) as stop:
        parser().parse_args(["serve", "--list-devices"])
    assert stop.value.code == 0 and called == [1]


def split(*args):
    (profile,), _ = configuration("m.gguf", *args)
    return profile.get("layer_split")


def test_several_gpus_in_a_list_all_take_part_in_its_order():
    named = {"stages": "auto", "device_order": "fixed", "devices": [{"device_uuid": name} for name in ("cuda:0", "hip:0", "level_zero:0")]}
    assert split("--device", "cuda:0,hip:0,level_zero:0") == named
    assert split("--device", "cuda:0, hip:0,level_zero:0", "--head-split", "last") == named
    assert split("--device", "cuda:0,hip:0,level_zero:0", "--tensor-split", "4,3,3", "--head-split", "2,1,1") == {
        **named, "layer_ratios": [4.0, 3.0, 3.0], "head_ratios": [2.0, 1.0, 1.0]}
    assert split("--device", "all") == {"stages": "auto"} and split("--device", "all", "--head-split", "even") == {"stages": "auto", "head_ratios": "even"}
    assert split("--device", "cuda:0") is None and split() is None


@pytest.mark.parametrize("args,why", [
    (("-ts", "4,3"), "needs the GPUs in their order"), (("--device", "all", "-ts", "4,3"), "needs the GPUs in their order"),
    (("--device", "all", "--head-split", "1,1"), "needs the GPUs in their order"),
    (("--device", "cuda:0,hip:0", "-ts", "4,3,3"), "3 shares for the 2 GPUs"), (("--device", "cuda:0,hip:0", "--head-split", "1"), "1 shares for the 2 GPUs"),
    (("--device", "cuda:0,hip:0", "-ts", "4,0"), "without layers"), (("--device", "cuda:0,hip:0", "-ts", "4,-1"), "from zero up"),
    (("--device", "cuda:0,hip:0", "-ts", "4,nan"), "from zero up"), (("--device", "cuda:0,hip:0", "--head-split", "0,0"), "from zero up"),
    (("--device", "cuda:0", "--head-split", "even"), "several GPUs"), (("--device", "cuda:0,hip:0", "--head-split", "auto"), "does not exist yet"),
    (("--device", "none"), "GPUs only"), (("--device", "all,cuda:0"), "already names every GPU"), (("--device", "cuda:0,"), "separated by commas")])
def test_impossible_divisions_are_refused_before_anything_is_opened(args, why, capsys):
    assert why in refused(capsys, "m.gguf", *args)


def test_images_are_opt_in():
    vision = lambda *flags: configuration("m.gguf", *flags)[0][0].get("vision")  # noqa: E731
    assert not vision() and vision("--no-mmproj") == {"enabled": False}
    assert vision("-mm", "auto") == {"enabled": True} and vision("--mmproj", "auto", "--vision-quant", "SQ4") == {"enabled": True, "quant": "SQ4"}
    assert vision("--mmproj", "own.gguf") == {"projector": "own.gguf"}
