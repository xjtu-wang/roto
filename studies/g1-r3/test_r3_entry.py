"""Exercise real G1 FK, SQP, independently read exports, rejected trials and resumable publication."""
from pathlib import Path

import numpy as np
import pytest
import r3_batch
import retarget

import conftest
from roto.quality.files import load
from roto.quality.source import file_hash


def fixture(path: Path, *, jump):
    source = conftest.write_fixture_bvh(path/"private.bvh")
    lines = source.read_text().splitlines()
    n = lines.index("Frames: 160")
    if jump:
        for i in range(n+9, n+16):
            values = lines[i].split()
            values[6], values[10] = "27.", "50."
            lines[i] = " ".join(values)
    source.write_text("\n".join(lines[:n]+["Frames: 20"]+lines[n+1:n+22])+"\n")
    return [str(source), "--dataset", "boneseed", "--rig", str(conftest.RIG), "--out", str(path/"result")]


def setup(monkeypatch):
    monkeypatch.setattr(r3_batch, "versions", lambda _: dict(git_dirty=False, git_commit="fixture"))
    monkeypatch.setattr(retarget, "provenance", lambda: dict(revision="fixture"))


def test_real_entry_default_and_corrupt_resume(tmp_path, monkeypatch):
    setup(monkeypatch)
    cmd = fixture(tmp_path, jump=False)
    out = tmp_path/"result"
    retarget.main([*cmd, "--prepare-only"])
    signature = file_hash(out/"settings.json")
    with pytest.raises(ValueError, match="preregistered"):
        retarget.main([*cmd, "--expected", "bad"])
    assert not (out/"clip").exists()
    retarget.main([*cmd, "--expected", signature])
    original = load(out/"complete.json")
    published, = load(out/"robot/index.json")
    assert published["profile"] == retarget.DEFAULT.upper()
    assert published["group"] == "screened"
    assert "private" not in str(published)
    path = out/published["file"]
    with np.load(path, allow_pickle=False) as f:
        assert f["qpos"].shape == (20, 36) and f["qvel"].shape == (20, 35)
        np.testing.assert_allclose(f["time"], np.arange(20)/120.)
        assert "private" not in str(f["info"])
    retarget.main(cmd)
    assert original == load(out/"complete.json")
    with pytest.raises(FileExistsError):
        retarget.main([*cmd, "--profile", "both"])
    with path.open("ab") as f:
        f.write(b"damage")
    with pytest.raises(ValueError, match="changed file"):
        retarget.main(cmd)


def test_real_entry_benchmark_and_failed_trials(tmp_path, monkeypatch):
    setup(monkeypatch)
    cmd = [*fixture(tmp_path, jump=True), "--profile", "both", "--benchmark"]
    out = tmp_path/"result"
    retarget.main(cmd)
    root = out/"results/clip"
    summary = load(out/"summary.json")
    assert set(summary) == {f"{k}{s}" for k in ("B40", "Q40") for s in ("", "_seed", "_cue", "_more", "_full")} | {
        "T", "H", "TB40", "TQ40"}
    for profile in ("B40", "Q40"):
        choice = load(root/(profile+"-decision.json"))
        assert choice["triggered"] and {"firm", "arms", "more"} <= set(choice["trials"])
        assert "more" not in choice["included"]["full"] and choice["selected"]["full"] != "more"
        assert choice["work_s"]["seed"] == choice["trials"]["more"]["budget_s"]
        assert len({choice["trials"][k]["initial"] for k in ("firm", "arms")}) == 2
        r = load(root/(profile+"_full.json"))["row"]
        base = load(root/(profile+".json"))["row"]
        assert r["seconds"] >= base["seconds"]+choice["work_s"]["seed"]
        assert r["wrist95"] == pytest.approx(r["ownW95"])
        assert r["exported"] == choice["scores"][choice["selected"]["full"]]["sha256"]
        assert r["denseChecks"] == 15*19
    assert len(load(out/"robot/index.json")) == 2
    retarget.main(cmd)
    with (out/"clip/r3/q40-more.npz").open("ab") as f:
        f.write(b"damage")
    with pytest.raises(ValueError, match="changed file"):
        retarget.main(cmd)
