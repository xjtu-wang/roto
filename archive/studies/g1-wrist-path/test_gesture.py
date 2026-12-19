"""Direct application, archive equivalence, and provenance checks on the pre-existing SOMA fixture."""
import json
from argparse import Namespace
from pathlib import Path

import experiment
import gesture
import numpy as np
import pytest

from roto.quality.files import load
from roto.quality.source import file_hash
from roto.scale import package, pipeline

DATA = Path(__file__).resolve().parents[3]/"tests"/"data"


@pytest.fixture(autouse=True)
def clean_source(monkeypatch):
    monkeypatch.setattr(gesture, "versions", lambda _: dict(git_commit="fixture", git_dirty=False))


@pytest.fixture()
def fixture(tmp_path):
    src = tmp_path/"fixture.bvh"
    with np.load(DATA/"soma_ref.npz", allow_pickle=False) as z:
        lines = str(z["bvh"]).splitlines()
    k = lines.index("Frames: 160")
    src.write_text("\n".join(lines[:k]+["Frames: 20"]+lines[k+1:k+22])+"\n")
    f = tmp_path/"inputs.json"
    f.write_text(json.dumps([dict(id="unit", split="dev", dataset="boneseed", path=src.name,
                                  sha256=file_hash(src), count=None, start=0)]))
    return [str(f), "--split", "dev", "--rig", str(DATA/"soma_rig.npz")]


@pytest.mark.parametrize("pair", [("b", "b18", "b40"), ("q", "q18", "q40")])
def test_profiles(pair):
    base, short, long = map(gesture.recipe, pair)
    assert base[1] == short[1] == long[1]
    assert base[2:] == (0., False, None)
    assert short[2:] == (.35, True, .018)
    assert long[2:] == (.35, True, .040)
    assert short[1] != gesture.recipe("b" if pair[0] == "q" else "q")[1]


def test_direct_matches_controlled_run(fixture, tmp_path, capsys):
    one, parent = tmp_path/"one", tmp_path/"reference"
    argv = [*fixture, "--out", str(one), "--profile", "q40", "--controls"]
    gesture.main(argv)
    result = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert result["recordings"] == 1
    assert sorted(result["methods"]) == ["team/hierarchy", "team/quadratic-track40"]
    for totals in result["methods"].values():
        assert totals["evaluated"] == 1 == totals["screened"]+totals["pending"]
    gesture.main(argv)
    gesture.main([*fixture, "--out", str(parent), "--profile", "q"])
    cfg = load(one/"settings.json")
    assert cfg["iterations"] == 16 and cfg["methods"] == ["quadratic-track40", "hierarchy"]
    both = load(one/"screened.json")+load(one/"pending.json")
    assert len(both) == 2
    for row in both:
        path = one/row["file"]
        assert file_hash(path) == row["sha256"]
        original = one/"unit"/(row["method"]+".npz")
        assert file_hash(original) == row["export_sha256"]
        with np.load(path, allow_pickle=False) as z, np.load(original, allow_pickle=False) as other:
            assert set(z.files) == set(package.ARRAYS)|{"info"}
            assert json.loads(str(z["info"]))["method"] == row["method"]
            for k in package.ARRAYS:
                np.testing.assert_array_equal(z[k], other[k])
        dense = load(one/"unit/team/dense"/(row["method"].split("/")[1]+".json"))
        assert dense["metrics"]["interpolated_checks"] == 15*19
    trial = tmp_path/"trial"
    record = experiment.prepare(parent/"unit", trial/"unit", ["team"], control="glide-no-soft")
    experiment.solve(record, "team", "track40", Namespace(run=parent, out=trial, control="glide-no-soft",
                                                          code={}, version=cfg["input"]["version"]))
    for variant in ("quadratic-track40.npz", "quadratic-track40-stages.npz"):
        with np.load(one/"unit/team"/variant) as x, np.load(trial/"unit/team"/variant) as y:
            for k in x.files:
                if k != "info":
                    np.testing.assert_array_equal(x[k], y[k])
    with pytest.raises(FileExistsError):
        gesture.main([*fixture, "--out", str(one), "--profile", "b18"])
    (one/both[0]["file"]).write_bytes(b"damage")
    with pytest.raises(FileExistsError, match="robot package"):
        gesture.main(argv)


def test_single_recording(fixture, tmp_path):
    out = tmp_path/"direct"
    source = tmp_path/"fixture.bvh"
    argv = [str(source), "--dataset", "boneseed", *fixture[-2:], "--out", str(out),
            "--scales", "r3", "--profile", "b18"]
    gesture.main(argv)
    assert len(load(out/"screened.json")+load(out/"pending.json")) == 1
    assert load(out/"clip/r3/wrist-track.json")["reference_sigma_s"] == .018
    source.write_bytes(b"change")
    with pytest.raises(FileExistsError):
        gesture.main(argv)


def test_dirty_sources_blocked(monkeypatch, fixture, tmp_path):
    monkeypatch.setattr(gesture, "versions", lambda _: dict(git_commit="fixture", git_dirty=True))
    with pytest.raises(RuntimeError, match="clean"):
        gesture.main([*fixture, "--profile", "q", "--out", str(tmp_path/"out")])
    assert not (tmp_path/"out").exists()


def test_existing_study_protected(fixture, tmp_path):
    settings = tmp_path/"settings.json"
    settings.write_text('{"profile":"glide"}')
    with pytest.raises(FileExistsError, match="gesture"):
        gesture.main([*fixture, "--profile", "q18", "--out", str(tmp_path)])
    assert load(settings) == {"profile": "glide"}


@pytest.mark.parametrize("profile", ["q", "q18", "b40"])
def test_invalid_source_and_unknown_profile(profile, tmp_path):
    with pytest.raises(SystemExit):
        gesture.parse([str(tmp_path/"absent.bvh"), "--profile", profile, "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        gesture.parse(["--profile", "auto"])


def test_brief_event_review():
    row = dict(issues={}, suspects=1, longArcs=0, elbowWindows=0, kneeWindows=0)
    assert pipeline.disposition(row, {"issues": {"ground": 2}}) == {"short_window": 1, "dense_ground": 2}


def test_help_only_includes_real_controls(capsys):
    with pytest.raises(SystemExit) as exc:
        gesture.parse(["--help"])
    assert exc.value.code == 0
    output = capsys.readouterr().out
    assert "--profile" in output and "hierarchy" in output and "16 subdivisions" in output
    assert "plain" not in output and "firm" not in output
