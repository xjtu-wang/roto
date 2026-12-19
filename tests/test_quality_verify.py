"""Independent replay should reject broken exports even if their solver info claims success."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import conftest
from roto import load_robot
from roto.quality.evidence import Policy, forearm_depth, support_events
from roto.quality.files import export
from roto.quality.replay import Geometry, read_export, substeps
from roto.quality.source import file_hash, read
from roto.quality.verify import Verifier, branch_signal


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    out = tmp_path_factory.mktemp("verify")
    robot = load_robot("unitree_g1")
    f = conftest.write_fixture_bvh(out / "fixture.bvh")
    record = dict(id="test", scene="flat", path=f.name, dataset="boneseed", sha256=file_hash(f))
    motion = read(record, out, robot, rig=conftest.RIG)
    q = np.tile(robot.bind_qpos, (len(motion.time), 1))
    q[:, 2] += .796
    return motion, robot, q, Geometry(robot)


def test_replay_rejects_stationary_t_pose_for_moving_subject(sample, tmp_path):
    motion, robot, q, geo = sample
    path = tmp_path / "bad.npz"
    export(path, q, motion, robot, {"status": "pass", "loss": 0})
    verifier = Verifier(robot, motion, geometry=geo)
    report = verifier.check(path)
    assert report["status"] == "failed"
    assert any(e["kind"] == "endpoint" for e in report["events"])
    assert report["metrics"]["ground_max_mm"] == 0.
    assert report["metrics"]["end_p95_mm"] > 500.
    assert verifier.traces["robot_pos"].shape == (len(q), geo.model.nbody, 3)


def test_replay_recomputes_geometry_and_joint_motion(sample, tmp_path):
    motion, robot, q, geo = sample
    path = tmp_path / "bad.npz"
    broken = q.copy()
    broken[5:8, 2] -= .03
    broken[13, 7] = 3.03
    export(path, broken, motion, robot, {})
    v = Verifier(robot, motion, geometry=geo)
    r = v.check(path)
    assert {"ground", "velocity", "limit"} <= {e["kind"] for e in r["events"]}
    assert r["metrics"]["ground_max_mm"] > 25.
    assert r["metrics"]["interpolated_checks"] > 0
    ankles = {e["part"] for e in r["events"] if e["kind"] == "ground" and e["start"] <= 6 <= e["stop"]}
    assert ankles == {"left_ankle_roll_link", "right_ankle_roll_link"}
    assert all(e["evidence"]["duration_s"] > 0. for e in r["events"] if e["kind"] == "ground")
    with np.load(path) as z:
        fields = dict(z)
    for field in ("qvel", "time", "joint_names", "source_frame"):
        np.savez(path, **{**fields, field: fields[field][::-1]})
        with pytest.raises(ValueError):
            read_export(path, geo.model, motion)
    m = replace(motion, meta={**motion.meta, "record": {"id": "test", "scene": "unknown"}})
    export(path, broken, m, robot, {})
    unknown = Verifier(robot, m, geometry=geo).check(path)
    assert unknown["metrics"]["ground_max_mm"] is None and not unknown["supports"]


def test_nested_intervals_retain_all_quarter_frames():
    cfg = Policy()
    steps = substeps([0., .105, .2, .9], [0., 0., 0., 2.], cfg)
    assert steps.tolist() == [4, 4, 8, 8]
    assert all({.25, .5, .75} <= set(np.arange(n) / n) for n in steps)
    with pytest.raises(ValueError, match="powers"):
        Policy(min_substeps=3)


def test_compensating_flip_vs_fast_punch():
    t = np.arange(20) / 30
    human = np.zeros((20, 3, 3))
    rot = np.tile(np.eye(3), (20, 3, 1, 1))
    q = np.zeros((20, 4))
    q[9:, :2] = [2.3, -1.9]
    score, detail = branch_signal(q, human, rot, human, t, Policy())
    assert score[9] == pytest.approx(2.3) and int(detail[9, 0]) == 8
    # Real high-speed movement of the source and wrist cannot be classified from a large joint increment alone.
    human[9:, 2, 0] = .5
    rot[9:, 1] = Rotation.from_rotvec([0., 1.9, 0.]).as_matrix()
    assert not branch_signal(q, human, rot, human, t, Policy())[0].any()


def test_pivot_slide_and_flight():
    t = np.arange(60) / 30.
    foot = np.zeros((60, 2, 4, 3))
    foot[:, 0, :2, 2] = .08
    foot[:, 1, :, 0] = t[:, None] * .35
    foot[40:, :, :, 2] = .15
    contacts, strength = support_events(foot, t, Policy())
    assert {s.corner for s in contacts if s.foot == 0} == {2, 3}
    assert {s.mode for s in contacts if s.foot == 1} == {"slide"}
    assert strength[-10:].max() == 0.


def test_crossing_depth_uses_chest_frame_even_during_turn():
    p = np.array([[[0., .2, 1.], [0., -.2, 1.]]])
    e = np.array([[[.16, .2, .7], [.24, -.2, .7]]])
    w = np.array([[[.16, -.22, 1.], [.24, .22, 1.]]])
    for r in (np.eye(3), Rotation.from_rotvec([0., 0., 1.37]).as_matrix()):
        depth, gap, *_ = forearm_depth(p @ r, e @ r, w @ r, np.zeros((1, 3)))
        assert depth[0] == pytest.approx(-.08) and gap[0] < .04
