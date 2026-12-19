"""Source clock, scale and axis checks. No datasets are needed."""
import numpy as np
import pytest

import conftest
from roto import load_robot
from roto.datasets import soma
from roto.quality.source import AXES, Motion, _lafan_axes, _segments, estimate_support_floor, file_hash, read


def test_soma_path_reuses_native_scale_slots_and_raw_clock(tmp_path):
    bvh = conftest.write_fixture_bvh(tmp_path / "clip.bvh")
    robot = load_robot("unitree_g1")
    row = dict(dataset="boneseed", path=bvh.name, sha256=file_hash(bvh))
    motion = read(row, tmp_path, robot, rig=conftest.RIG)
    clip = soma.load_clip(bvh, robot, conftest.RIG)
    np.testing.assert_array_equal(clip.source.targets, motion.source.targets)
    np.testing.assert_array_equal(clip.source.normal_targets, motion.source.normal_targets)
    assert motion.meta["scale"] == clip.info["scale"]
    motion.save(tmp_path / "result.npz")
    m = Motion.load(tmp_path / "result.npz")
    np.testing.assert_array_equal(m.joints, motion.joints)
    np.testing.assert_allclose(m.source_frame / m.meta["raw_fps"], m.time / np.sqrt(m.meta["scale"]))
    with np.load(tmp_path / "result.npz") as z:
        fields = dict(z)
    for key in ("source_frame", "source_time", "parents"):
        np.savez(tmp_path / "bad.npz", **{**fields, key: fields[key][::-1]})
        with pytest.raises(ValueError, match="clock or skeleton"):
            Motion.load(tmp_path / "bad.npz")
    with pytest.raises(ValueError, match="digest"):
        read({**row, "sha256": ""}, tmp_path, robot, rig=conftest.RIG)


def test_neutral_bone_frames_and_unilateral_lift():
    robot = load_robot("unitree_g1")
    assert np.linalg.det(AXES) == 1
    np.testing.assert_allclose(np.linalg.det(_lafan_axes()), 1.)
    p = np.zeros((16, 22, 3))
    p[:, 1, 1], p[:, 2, 1] = .1, -.1
    p[:, 7:9, 2] = .05
    p[8:, 20, 2] = .55
    for kind, rest in [("lafan-segments", _lafan_axes()), ("smplx-segments", np.tile(AXES, (22, 1, 1)))]:
        f = _segments(p.copy(), np.tile(rest, (16, 1, 1, 1)), np.arange(16), {"binding": kind}, robot)
        diff = f.source.targets[-1] - f.source.targets[0]
        left = np.char.startswith(robot.slots["body_names"], "left_wrist")
        np.testing.assert_allclose(diff[left, 2], .55)
        np.testing.assert_array_equal(diff[~left], 0.)
        np.testing.assert_allclose(f.source.normal_targets[0], robot.slots["bind_world_normals"], atol=1e-7)


def test_floor_no_reliable_contact_and_drift():
    z = np.tile(np.linspace(.12, .7, 20)[:, None], (1, 2))
    assert estimate_support_floor(z, 30.)[1]["note"] == "unknown"
    z = np.tile(np.linspace(.01, .02, 20)[:, None], (1, 2))
    floor, evidence = estimate_support_floor(z, 30.)
    assert floor == pytest.approx(.015) and evidence["drift_m"] > .007
