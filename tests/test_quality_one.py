"""A normal viewer can read a standalone export. Unknown scenes remain outside the library."""
import json

import numpy as np
import pytest

import conftest
from roto import load_robot, problem_from_source, solve
from roto.quality.__main__ import process
from roto.quality.files import load
from roto.quality.source import Motion, file_hash


def test_single_v0_reproduces_normal_solver_and_protects_outputs(tmp_path):
    source = conftest.write_fixture_bvh(tmp_path / "raw.bvh")
    dest = tmp_path / "out"
    result = process(source, dest, dataset="boneseed", rig=conftest.RIG, repair=False)
    human = Motion.load(dest / "human.npz")
    expected, _ = solve(problem_from_source(human.source, load_robot("unitree_g1")))
    with np.load(dest / "trace.npz") as trace:
        np.testing.assert_array_equal(trace["refined"], expected)
    with np.load(dest / "best.npz", allow_pickle=False) as z:
        assert {"qpos", "qvel", "fps", "time", "stem", "joint_names", "info"} <= set(z.files)
        assert "g1_retarget.xml" in json.loads(str(z["info"]))["versions"]["assets"]
    assert result == load(dest / "result.json")
    assert (dest / "library/raw.npz").is_file() == result["admitted"]
    assert file_hash(dest / "best.npz") == file_hash(dest / "original.npz")
    with pytest.raises(FileExistsError):
        process(source, dest, dataset="boneseed", rig=conftest.RIG)


def test_single_v1b_unknown_scene_has_no_automatic_repairs(tmp_path):
    path = conftest.write_fixture_bvh(tmp_path / "sample.bvh")
    dest = tmp_path / "out"
    result = process(path, dest, dataset="boneseed", rig=conftest.RIG, scene="unknown", method="v1b")
    assert not result["admitted"] and not (dest / "library").exists()
    assert not (dest / "targeted").exists()
    assert load(dest / "best.json")["metrics"]["ground_max_mm"] is None
    assert load(dest / "solve.json")["selection"]["first_break"] is None
    with pytest.raises(ValueError, match="--rig"):
        process(path, tmp_path / "no-rig", dataset="boneseed")
