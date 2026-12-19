"""Exercise the public entrypoint, including reusing identical results and rejecting changed measurements."""
import json

import numpy as np
import pytest

import conftest
from roto.quality.files import load
from roto.quality.source import file_hash
from roto.scale import pipeline as run


def test_one_recording_with_controls_and_dense_replay(tmp_path, monkeypatch):
    bvh = conftest.write_fixture_bvh(tmp_path/"sample.bvh")
    rows = bvh.read_text().splitlines()
    n = rows.index("Frames: 160")
    bvh.write_text("\n".join(rows[:n]+["Frames: 20"]+rows[n+1:n+22])+"\n")
    out = tmp_path/"run"
    cmd = [str(bvh), "--out", str(out), "--dataset", "boneseed", "--rig", str(conftest.RIG),
           "--dense", "--controls"]
    # Also exercise this test from a working tree with active tracked edits.
    monkeypatch.setattr(run, "versions", lambda _: dict(git_dirty=False, git_commit="test-fixture"))
    entry, = run.main(cmd)
    folder = out/"clip"/"team"
    h = load(folder/"selected.json")
    assert h["output_sha256"] == file_hash(out/entry["file"]) == entry["sha256"]
    assert file_hash(folder/(h["selected"].split("/")[1]+".npz")) == entry["sha256"]
    assert h["candidate_review_s"] > 0. and h["candidate_audit_s"] > 0.
    assert len(h["history"]) == (1+len(run.RETRIES) if h["trigger"] else 1)
    assert (load(out/"screened.json")+load(out/"pending.json")) == [entry]
    assert load(folder/"dense"/"selected.json")["settings"]["min_substeps"] == 16
    with np.load(out/entry["file"], allow_pickle=False) as z:
        assert z["qpos"].shape == (20, 36) and z["qvel"].shape == (20, 35)
        np.testing.assert_allclose(z["time"], np.arange(20)/120.)
    assert run.main(cmd) == [entry]
    assert load(out/"timing.json")["invocation"] == "cold"
    (out/"timing.json").unlink()
    assert run.main(cmd) == [entry]
    assert load(out/"timing.json")["invocation"] == "resumed"
    with pytest.raises(FileExistsError):
        run.main(cmd+["--scales", "native"])
    # A stats-only resume may never pass through a damaged pose archive.
    with (out/entry["file"]).open("ab") as f:
        f.write(b"damage")
    with pytest.raises(FileExistsError):
        run.main(cmd)


def test_manifest_checks_original_bytes_and_rejects_path_traversal(tmp_path):
    file = tmp_path/"inputs.json"
    source = tmp_path/"a.bvh"
    source.write_text("demo")
    row = dict(id="ok", split="test", path=source.name, dataset="lafan", sha256=file_hash(source))
    file.write_text(json.dumps([row]))
    opts = [str(file), "--out", str(tmp_path/"runs"), "--split", "test"]
    args, rows = run.arguments(opts)
    assert rows[0] == dict(row, scene="flat", group="unspecified", action="a")
    assert run.verify_sources(args, rows) == dict(rig=None, models={})
    source.write_text("changed")
    with pytest.raises(ValueError, match="recording changed"):
        run.verify_sources(args, rows)
    file.write_text(json.dumps([dict(row, id="../bad")]))
    with pytest.raises(ValueError, match="clip ID"):
        run.arguments(opts)
    with pytest.raises(SystemExit):
        run.arguments([str(source), "--dataset", "boneseed", "--out", str(tmp_path/"run")])


def test_report_rejects_unmeasured_events_and_preserves_soft_endpoints():
    row = dict(longArcs=0, elbowWindows=0, kneeWindows=0, suspects=0, issues={}, wrist95=20., ankle95=16.)
    assert run.disposition(row) == {}
    assert run.disposition(dict(row, elbowWindows=1), dict(issues={"ground": 1})) == {
        "persistent_elbow": 1, "dense_ground": 1}
    with pytest.raises(ValueError):
        run.disposition(dict(row, longArcs=None))
    assert run.methods(["team", "r3"], False) == [
        "team/"+run.PRIMARY, "team/selected", "r3/"+run.PRIMARY]
