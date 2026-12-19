"""Public discovery, validation, hashing, multi-format dispatch and cached product checks."""
import json
import os
import runpy
from pathlib import Path

import numpy as np
import pytest

from roto import cli
from roto.inputs.commands import layout
from roto.quality.files import load
from roto.quality.source import file_hash
from roto.retarget.problem import REPO_ROOT
from roto.scale import pipeline

CONFIG = REPO_ROOT/"configs"/"inputs"


@pytest.fixture
def demo(tmp_path):
    runpy.run_path(str(REPO_ROOT/"examples/create_motion.py"))["make"](tmp_path)
    return tmp_path


def row(d, name):
    p = d/(name+".npz")
    return dict(id=name, path=p.name, sha256=file_hash(p), split="test", start=1, count=4)


def test_inspect_no_pickle_or_overwrite(demo, capsys):
    p = demo/"unsafe.npz"
    np.savez(p, joint_names=["hip"], payload=np.array([None], dtype=object))
    draft = demo/"draft.json"
    cli.main(["inspect", str(p), "--template", str(draft)])
    report = json.loads(capsys.readouterr().out)
    assert report["fields"]["payload"]["object_array"] and report["joint_names"] == ["hip"]
    assert load(draft)["version"] == 1
    assert load(draft)["axes"] == ["?", "?", "?"]
    assert len(load(draft)["joints"]) == 22
    original = draft.read_bytes()
    with pytest.raises(SystemExit, match="File exists"):
        cli.main(["inspect", str(p), "--template", str(draft)])
    assert original == draft.read_bytes()
    with pytest.raises(ValueError, match="BVH or NPZ"):
        layout(demo/"clip.fbx")


def test_preflight_does_not_solve_or_create_a_run(demo, capsys, monkeypatch):
    monkeypatch.chdir(demo)
    before = set(demo.iterdir())
    opts = ["check", "capture.npz", "--config", str(CONFIG/"xyz-quaternion.toml")]
    cli.main(opts)
    result = json.loads(capsys.readouterr().out)
    assert result["valid"] == result["total"] == 1
    info, = result["records"]
    assert info["frames"] == 121 and info["fps"] == 120 and info["warnings"] == []
    assert info["adapter"]["columns"]["pelvis"] == 21
    assert set(demo.iterdir()) == before
    with pytest.raises(SystemExit) as exc:
        cli.main([*opts, "--count", "2", "--strict", "--report", "check.json"])
    assert exc.value.code == 2 and load(Path("check.json"))["records"][0]["warnings"]
    with pytest.raises(SystemExit, match="File exists"):
        cli.main([*opts, "--report", "check.json"])


def test_check_reports_good_and_bad_entries_together(demo, capsys):
    a = dict(row(demo, "motion"), dataset="motion")
    b = dict(row(demo, "capture"), config=str(CONFIG/"xyz-quaternion.toml"), sha256="not-the-digest")
    manifest = demo/"all.json"
    manifest.write_text(json.dumps([a, b]))
    with pytest.raises(SystemExit) as exc:
        cli.main(["check", str(manifest), "--split", "test"])
    assert exc.value.code == 2
    result = json.loads(capsys.readouterr().out)
    assert result["valid"] == 1 and result["total"] == 2
    assert result["records"][0]["id"] == "motion"
    assert "recording changed" in result["records"][1]["error"]


def test_one_config_is_relative_to_manifest_and_assets_relative_to_config(demo, monkeypatch):
    with np.load(demo/"local.npz") as z:
        clips = dict(z)
    directory = demo/"schema"
    directory.mkdir()
    skeleton = directory/"skeleton.npz"
    np.savez(skeleton, **{k: clips.pop(k) for k in ["parents", "joint_names", "offsets"]})
    np.savez(demo/"local.npz", **clips)
    cfg = directory/"adapter.toml"
    cfg.write_text((CONFIG/"local-fk.toml").read_text()+'\n[skeleton]\nfile = "skeleton.npz"\n')
    manifest = demo/"all.json"
    manifest.write_text(json.dumps([dict(row(demo, "motion"), dataset="motion"),
                                    dict(row(demo, "local"), config="schema/adapter.toml")]))
    monkeypatch.chdir(directory)
    argv = ["../all.json", "--split", "test", "--out", "../batch"]
    cli.main(argv)
    s = load(demo/"batch/settings.json")
    assert s["ids"] == ["motion", "local"] and s["profiles"].keys() == {"B40"}
    stage = load(demo/"batch/local/input.json")
    assert stage["protocol"]["adapters"].keys() == {"local"}
    receipt = s["input"]["adapters"]["local"]
    assert receipt["config_sha256"] == file_hash(cfg)
    assert receipt["skeleton_sha256"] == file_hash(skeleton)
    assert receipt["recording_sha256"] == file_hash(demo/"local.npz")
    assert stage["adapter"]["resolved_skeleton_sha256"]
    assert all(stage["adapter"][k] == v for k, v in receipt.items())
    index = load(demo/"batch/robot/index.json")
    assert len(index) == 2 and {i["clip"] for i in index} == {"motion", "local"}
    assert all(i["profile"] == "B40" and i["scale"] == "r3" for i in index)
    with np.load(demo/"batch"/index[0]["file"]) as z:
        assert z["qpos"].shape == (13, 36) and z["fps"] == 120.
    hashes = {f: file_hash(f) for f in (demo/"batch").rglob("*") if f.is_file()}
    cli.main(argv)
    assert all(file_hash(f) == h for f, h in hashes.items())
    for f in (skeleton, cfg):
        data = f.read_bytes()
        f.write_bytes(data+b"\n")
        with pytest.raises(SystemExit, match="changed settings"):
            cli.main(argv)
        f.write_bytes(data)
    assert all(file_hash(f) == h for f, h in hashes.items())


def test_single_and_shared_config_batch(demo, monkeypatch):
    monkeypatch.chdir(demo)
    cfg = str(CONFIG/"xyz-quaternion.toml")
    argv = ["capture.npz", "--config", cfg, "--start", "1", "--count", "4", "--out", "single"]
    cli.main(argv)
    spec, = load(Path("single/source.json"))
    assert spec["dataset"] == "custom"
    assert (demo/"single"/spec["config"]).resolve() == Path(cfg)
    with pytest.raises(SystemExit):
        cli.main([*argv, "--dataset", "motion"])
    record = row(demo, "capture")
    Path("recordings.json").write_text(json.dumps([record, dict(record, id="second", start=4)]))
    opts = ["recordings.json", "--split", "test", "--out", "extra", "--config", cfg, "--ids", "capture"]
    parsed, rows = cli.arguments(opts)
    assert rows == [dict(record, dataset="custom", config=os.path.relpath(cfg, demo),
                         group="unspecified", scene="flat", action="capture")]
    assert pipeline.verify_sources(parsed, rows)["adapters"]["capture"]["config_sha256"] == file_hash(cfg)
    cli.main(opts)
    first = load(Path("single/robot/index.json"))[0]
    second = load(Path("extra/robot/index.json"))[0]
    with np.load(Path("single")/first["file"]) as a, np.load(Path("extra")/second["file"]) as b:
        for k in ("qpos", "qvel", "source_frame", "time"):
            np.testing.assert_array_equal(a[k], b[k])


@pytest.mark.parametrize("change,msg", [
    (dict(config="some.toml", dataset="motion"), "conflicts"),
    (dict(dataset="custom"), "needs a config"),
    (dict(dataset="motion", count=-1), "frame range"),
    (dict(dataset="motion", start=1.2), "frame range"),
])
def test_reject_bad_manifest_before_writing(demo, change, msg):
    f = demo/"manifest.json"
    f.write_text(json.dumps([dict(row(demo, "motion"), **change)]))
    with pytest.raises(SystemExit, match=msg):
        cli.main([str(f), "--split", "test", "--out", str(demo/"result")])
    assert not (demo/"result").exists()


def test_index_tree_and_named_fields(demo, capsys, monkeypatch):
    monkeypatch.chdir(demo)
    cli.main(["inspect", "capture.npz", "--names", "labels", "--template", "draft.json"])
    assert json.loads(capsys.readouterr().out)["joint_names"][-1] == "Body:Hips"
    assert load(Path("draft.json"))["fields"]["joint_names"] == "labels"
    with pytest.raises(SystemExit):
        cli.main(["inspect", "capture.npz", "--names", "name_typo"])
    for subject in ("b", "a"):
        directory = demo/"source"/subject
        directory.mkdir(parents=True)
        (directory/"same.npz").write_bytes((demo/"capture.npz").read_bytes())
    manifest = demo/"lists/selection.json"
    argv = ["manifest", "source", "--config", str(CONFIG/"xyz-quaternion.toml"), "--pattern", "**/*.npz",
            "--output", str(manifest)]
    cli.main(argv)
    assert json.loads(capsys.readouterr().out)["recordings"] == 2
    assert [r["id"] for r in load(manifest)] == ["a--same", "b--same"]
    assert load(manifest)[0]["path"] == "../source/a/same.npz"
    cli.main(["check", str(manifest), "--split", "test", "--strict"])
    assert json.loads(capsys.readouterr().out)["valid"] == 2
    with pytest.raises(SystemExit, match="File exists"):
        cli.main(argv)
    with pytest.raises(SystemExit):
        cli.main([*argv, "--pattern", "../*.npz"])


def test_manifest_skips_sidecar_and_handles_standard(demo):
    cfg = demo/"adapter.toml"
    (demo/"rig.npz").write_bytes(b"not a recording")
    cfg.write_text((CONFIG/"xyz-quaternion.toml").read_text()+'\n[skeleton]\nfile = "rig.npz"\n')
    f = demo/"recordings.json"
    cli.main(["manifest", str(demo), "--config", str(cfg), "--output", str(f)])
    assert {item["id"] for item in load(f)} == {"motion", "local", "capture"}
    built_in = demo/"standard.json"
    cli.main(["manifest", str(demo), "--dataset", "motion", "--pattern", "motion*.npz",
              "--split", "dev", "--output", str(built_in)])
    r, = load(built_in)
    assert r["path"] == "motion.npz" and r["split"] == "dev" and "config" not in r
    cli.main(["check", str(built_in), "--split", "dev", "--strict"])


def test_invalid_body_config_reports_clip(demo):
    cfg = demo/"bad.json"
    cfg.write_text('{"version": 1, "format": "smpl", "units": "m", "axes": ["Z","X","Y"], "model": "body.npz"}')
    path = demo/"corrupt.npz"
    path.write_bytes(b"not an npz file")
    with pytest.raises(SystemExit, match="clip: invalid input configuration"):
        cli.main([str(path), "--config", str(cfg), "--out", str(demo/"bad")])
    assert not (demo/"bad/settings.json").exists()
