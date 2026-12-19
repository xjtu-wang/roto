"""Check separation from the control and reject garbled source or stage data."""
from dataclasses import asdict

import pytest
from experiment import VARIANTS, prepare

from roto.quality.files import dump, load
from roto.quality.source import file_hash
from roto.scale.motion import COSTS


def fixture(tmp_path):
    src, dst = (tmp_path/f/"clip" for f in ("control", "wrist"))
    f = src/"team"
    f.mkdir(parents=True)
    for i, p in enumerate((src/"human.npz", src/"targets.npz", f/"glide-lm.npz", f/"glide-lm-stages.npz")):
        p.write_bytes(bytes([i]))
    record = dict(id="clip")
    source = file_hash(src/"human.npz")
    dump(src/"input.json", dict(input_record=record, human_sha256=source, targets_sha256=file_hash(src/"targets.npz")))
    dump(f/"glide-lm.json", dict(input_record=record, source_hash=source, scale="team", method="glide-lm",
                                seed="hierarchy", seed_scale="team", max_iter=16, config=asdict(COSTS["glide"]),
                                output_sha256=file_hash(f/"glide-lm.npz"),
                                trace_sha256=file_hash(f/"glide-lm-stages.npz")))
    return src, dst


def test_single_factor():
    assert VARIANTS["damp"][0] == VARIANTS["track"][0] > 0
    assert VARIANTS["damp"][1:] == (False, 1.)
    assert VARIANTS["track"][1:] == (True, 1.)
    assert VARIANTS["pose"] == (0., True, 2.)


def test_independent_copy(tmp_path):
    src, dst = fixture(tmp_path)
    for _ in range(2):
        assert prepare(src, dst, ["team"]) == dict(id="clip")
    (dst/"human.npz").write_bytes(b"changed")
    assert (src/"human.npz").read_bytes() == bytes([0])
    with pytest.raises(ValueError):
        prepare(src, dst, ["team"])


@pytest.mark.parametrize("file", ["human.npz", "targets.npz", "team/glide-lm.npz", "team/glide-lm-stages.npz"])
def test_damaged_control(tmp_path, file):
    src, dst = fixture(tmp_path)
    (src/file).write_bytes(b"changed")
    with pytest.raises(ValueError):
        prepare(src, dst, ["team"])


@pytest.mark.parametrize("key, value", [("scale", "native"), ("max_iter", 12),
                                        ("seed", "firm"), ("config", {})])
def test_wrong_trial(tmp_path, key, value):
    src, dst = fixture(tmp_path)
    f = src/"team/glide-lm.json"
    c = load(f)
    c[key] = value
    dump(f, c)
    with pytest.raises(ValueError):
        prepare(src, dst, ["team"])

@pytest.mark.parametrize("name", list(VARIANTS))
def test_position_and_rate_are_independent(name):
    from experiment import configuration

    standard, first, *regular = configuration("glide", name)
    quadratic, second, *constant = configuration("glide-no-soft", name)
    assert standard == "wrist-"+name and quadratic == "quadratic-"+name
    assert regular == constant == [*VARIANTS[name][:2], .040 if name == "track40" else .018]
    config = asdict(first)
    assert config["tracking"]["floor"] == .08
    config["tracking"]["floor"] = 1.
    assert asdict(second) == config
    assert first.wrist_axis == second.wrist_axis == (44. if name == "pose" else 22.)


def test_quadratic_requires_matched_parent(tmp_path):
    src, dst = fixture(tmp_path)
    first, second = src/"team"/"glide-lm", src/"team"/"glide-no-soft-lm"
    for ext in (".npz", "-stages.npz"):
        second.with_name(second.name+ext).write_bytes(first.with_name(first.name+ext).read_bytes())
    record = load(first.with_suffix(".json"))
    record["method"] = second.name
    dump(second.with_suffix(".json"), record)
    with pytest.raises(ValueError, match="incompatible control"):
        prepare(src, dst, ["team"], "glide-no-soft")
    record["config"] = asdict(COSTS["glide-no-soft"])
    dump(second.with_suffix(".json"), record)
    assert prepare(src, dst, ["team"], "glide-no-soft") == {"id": "clip"}
    assert load(dst/"team"/"glide-no-soft-lm.json") == record
    assert not (dst/"team"/"glide-lm.json").exists()
    with pytest.raises(ValueError, match="unknown position"):
        prepare(src, dst, ["team"], "glide-light")
