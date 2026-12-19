"""Package real short pipeline runs, exercising corruption, provenance and robot-only delivery."""
import csv
import io
import json
import shutil
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pytest

import conftest
from roto.quality.files import load
from roto.quality.source import file_hash
from roto.scale import package, pipeline


def _run(path, *, dense=True, scales=("team", "native", "r3"), manifest=True, jump=False):
    path.mkdir(parents=True, exist_ok=True)
    src = conftest.write_fixture_bvh(path/"private_recording.bvh")
    lines = src.read_text().splitlines()
    n = lines.index("Frames: 160")
    if jump:
        for i in range(n+9, n+16):
            values = lines[i].split()
            values[6], values[10] = "27.", "50."
            lines[i] = " ".join(values)
    src.write_text("\n".join(lines[:n]+["Frames: 20"]+lines[n+1:n+22])+"\n")
    run = path/"run"
    source = [str(src), "--dataset", "boneseed"]
    if manifest:
        record = dict(id="clip", dataset="boneseed", action="demo", group="ordinary", split="dev", scene="flat",
                      path=src.name, sha256=file_hash(src), start=0, count=None)
        file = path/"manifest.json"
        file.write_text(json.dumps([record]))
        source = [str(file), "--split", "dev"]
    opts = ["--dense", "--controls"] if dense else []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline, "versions", lambda _: dict(git_dirty=False, git_commit="fixture"))
        pipeline.main([*source, "--out", str(run), "--rig", str(conftest.RIG), "--scales", *scales, *opts])
    return run


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("bundle"))


def test_command_packages_by_scale_exact_robot_arrays_and_no_source_data(study, tmp_path):
    dest = tmp_path/"handoff"
    command = [sys.executable, "-m", "roto.scale.package", str(study), str(dest)]
    before = package._files(study)
    result = json.loads(subprocess.check_output(command, timeout=60))
    assert result["dense_checked"]
    index = load(dest/"index.json")
    assert set(result["counts"]) == set(index["scales"]) == {"team", "native", "r3"}
    for entry in load(study/"screened.json"):
        folder = dest/entry["scale"]
        assert result["counts"][entry["scale"]] == {"screened": 1, "pending": 0}
        with ZipFile(folder/"screened.zip") as archive:
            assert archive.namelist() == ["trajectories/000001.npz", "index.csv"]
            assert archive.read("index.csv") == (folder/"screened.csv").read_bytes()
            row, = csv.DictReader(io.StringIO(archive.read("index.csv").decode("utf-8-sig")))
            assert row["clip"] == "clip" and row["export_sha256"] == entry["sha256"]
            assert row["group"] == "screened" and row["method"] == entry["method"]
            with np.load(io.BytesIO(archive.read(row["file"])), allow_pickle=False) as delivered, \
                    np.load(study/entry["file"], allow_pickle=False) as old:
                assert set(delivered.files) == {
                    "qpos", "qvel", "time", "source_frame", "fps", "stem", "joint_names", "info"}
                for k in package.ARRAYS:
                    assert delivered[k].dtype == old[k].dtype
                    np.testing.assert_array_equal(delivered[k], old[k])
                assert "private_recording" in str(old["info"])
                assert set(json.loads(str(delivered["info"]))) == {"clip", "scale", "method", "retry", "changed"}
                assert "private_recording" not in str(delivered["info"])
        with ZipFile(folder/"pending.zip") as archive:
            assert archive.namelist() == ["index.csv"]
            assert not list(csv.DictReader(io.StringIO(archive.read("index.csv").decode("utf-8-sig"))))
    snapshot = package._files(dest)
    assert package.package(study, dest) == index
    assert package._files(dest) == snapshot and package._files(study) == before
    damaged = dest/"r3"/"screened.zip"
    damaged.write_bytes(b"edited")
    with pytest.raises(FileExistsError):
        package.package(study, dest)
    assert damaged.read_bytes() == b"edited"


def test_actual_retry_including_rejected_candidates_and_non_dense_pending(tmp_path):
    run = _run(tmp_path, scales=("team",), dense=False, manifest=False, jump=True)
    selected = load(run/"clip/team/selected.json")
    assert selected["trigger"] and len(selected["inspected"]) == 3
    out = tmp_path/"delivery"
    result = package.package(run, out)
    assert not result["dense_checked"]
    assert result["scales"]["team"]["pending"]["count"] == 1
    assert result["scales"]["team"]["screened"]["count"] == 0
    table = (out/"team/pending.csv").read_text(encoding="utf-8-sig")
    assert "private_recording" not in table
    row, = csv.DictReader(io.StringIO(table))
    assert row["dense_checked"] == "False" and row["retry"] == "True"
    assert row["method"] == selected["selected"] and json.loads(row["review"])
    excluded = next(m for m in pipeline.RETRIES if "team/"+m != selected["selected"])
    with (run/"clip"/"team"/(excluded+".npz")).open("ab") as f:
        f.write(b"modified")
    with pytest.raises(ValueError):
        package.package(run, tmp_path/"damaged")
    assert not (tmp_path/"damaged").exists()


@pytest.mark.parametrize("relative", ["manifest.json", "private_recording.bvh", "run/clip/human.npz",
                                      "run/clip/targets.npz", "run/clip/team/selected.npz",
                                      "run/clip/team/checked/selected.npz",
                                      f"run/clip/r3/review/{pipeline.PRIMARY}.npz",
                                      "run/clip/team/dense/selected.npz",
                                      f"run/clip/native/{pipeline.PRIMARY}-stages.npz"])
def test_tampered_file_never_publishes_a_partial_bundle(study, tmp_path, relative):
    copy = shutil.copytree(study.parent, tmp_path/"copy")
    with (copy/relative).open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError):
        package.package(copy/"run", tmp_path/"output")
    assert not (tmp_path/"output").exists()


@pytest.mark.parametrize("file,key", [
    ("settings", "policy"), ("settings", "cost"), ("settings", "ids"), ("clip/input", "input_record"),
    ("clip/team/selected", "audits"), ("clip/team/selected", "history"), ("clip/team/selected", "trigger"),
    ("clip/team/selected", "selected"), (f"clip/native/dense/{pipeline.PRIMARY}", "method"),
    ("clip/team/dense/selected", "issues"), ("clip/team/review/selected", "source_hash"),
    ("clip/team/checked/selected", "version"), (f"clip/team/{pipeline.PRIMARY}", "initial_sha256")])
def test_conflicting_metadata_never_publishes(study, tmp_path, file, key):
    run = shutil.copytree(study.parent, tmp_path/"copy")/"run"
    path = run/(file+".json")
    data = load(path)
    data[key] = ["clip", "clip"] if key == "ids" else "wrong"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        package.package(run, tmp_path/"output")
    assert not (tmp_path/"output").exists()


def test_wrong_cohort_and_short_dense_check_are_rejected_even_with_updated_hash(study, tmp_path):
    run = shutil.copytree(study.parent, tmp_path/"copy")/"run"
    rows = load(run/"screened.json")
    (run/"screened.json").write_text(json.dumps(rows[1:]))
    (run/"pending.json").write_text(json.dumps(rows[:1]))
    with pytest.raises(ValueError, match="screened index"):
        package.verify(run)
    (run/"screened.json").write_text(json.dumps(rows))
    (run/"pending.json").write_text("[]")
    dense = run/"clip/team/dense/selected.npz"
    shutil.copyfile(run/"clip/team/review/selected.npz", dense)
    report = load(dense.with_suffix(".json"))
    report["trace_sha256"] = file_hash(dense)
    dense.with_suffix(".json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="dense samples"):
        package.verify(run)

@pytest.mark.parametrize("key", ["limit", "velocity", "tendon"])
def test_cannot_publish_unreported_limits(study, tmp_path, key):
    run = shutil.copytree(study.parent, tmp_path/"copy")/"run"
    path = run/"clip/team/dense/selected.json"
    result = load(path)
    assert not result["issues"]
    result["metrics"][key+"_max"] = .8
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="measurement conflicts"):
        package.verify(run)
