"""Independent G1 knee signs, true lower limits, exact dwell and nonzero straight-leg offsets."""
import json

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roto import kin, load_robot
from roto.quality.replay import Geometry
from roto.scale.counterfactual import known
from roto.scale.knee import measure, trace
from roto.scale.swivel import measure as swivel


@pytest.fixture(scope="module")
def rig():
    robot = load_robot("unitree_g1")
    return robot, kin.load_model(robot.model_path)


@pytest.mark.parametrize("fps", [1, 30, 60, 120])
def test_interpolation_and_two_knees_are_independent(rig, fps):
    robot, m = rig
    t = np.arange(4*fps+1)/fps
    q = np.tile(robot.bind_qpos, (len(t), 1))
    left, right = (m.joint(s+"_knee_joint") for s in ("left", "right"))
    q[:, left.qposadr[0]] = np.deg2rad(np.interp(t, np.arange(5), [1., -1., 0., -2., 1.]))
    q[:, right.qposadr[0]] = right.range[0]+np.deg2rad(np.interp(t, np.arange(5), [2., .5, .5, .5, 2.]))
    saved = q.copy()
    q.setflags(write=False)
    result = measure(robot, q, fps)
    json.dumps(result, allow_nan=False)
    np.testing.assert_array_equal(q, saved)
    a, b = (result["limbs"][s+"_leg"] for s in ("left", "right"))
    assert result["duration_s"] == 4.
    assert a["negative"]["seconds"] == pytest.approx(19./6.)
    assert a["negative"]["longest_s"] == pytest.approx(5./3.)
    first, second = a["negative"]["windows"]
    assert first["start_s"] == .5 and first["stop_s"] == second["start_s"] == 2.
    assert second["stop_s"] == pytest.approx(11./3.)
    assert not a["near_limit"]["frames"] and not b["below_limit"]["frames"]
    assert b["negative"]["fraction"] == 1.
    assert b["near_limit"]["fraction"] == pytest.approx(2./3.)
    assert b["near_limit"]["threshold_deg"] == pytest.approx(np.rad2deg(right.range[0])+1.)
    if fps == 1:
        assert a["negative"]["frames"] == 2 and b["near_limit"]["frames"] == 3


def test_exact_boundaries_singleton_and_violation(rig):
    robot, m = rig
    q = np.tile(robot.bind_qpos, (6, 1))
    j = m.joint("left_knee_joint")
    q[:, j.qposadr[0]] = j.range[0]+np.deg2rad([1., 1., 0., -.5, 0., 1.])
    row = measure(robot, q, 60)["limbs"]["left_leg"]
    assert row["near_limit"]["frames"] == row["negative"]["frames"] == 6
    assert row["below_limit"]["frames"] == 1
    assert row["below_limit"]["seconds"] == pytest.approx(2./60.)
    assert row["min_frame"] == 3
    sample = measure(robot, q[:1], 60)["limbs"]["left_leg"]
    assert sample["near_limit"]["fraction"] == 1. and sample["negative"]["seconds"] == 0.
    assert sample["below_limit"]["windows"] == []


def test_straight_knee_can_trigger_strict_angular_diagnostic(rig):
    robot, _ = rig
    q = robot.bind_qpos.copy()
    q[2], q[14] = .85, -.8
    q[8:10] = np.deg2rad([-25., -95.])
    geo = Geometry(robot)
    assert min(geo.forward(q)[:2]) > 0.
    assert all(v.max(initial=0.) == 0. for v in geo.limits(q[None], np.zeros((1, geo.model.nv))).values())
    poses = np.tile(q, (61, 1))
    target = known(robot, poses, 60)
    x = target.xyz.copy()
    # A synthetic forward-bent source with the same hip and ankle. Hinge flexion is zero in G1.
    forward = np.cross(x[:, 7]-x[:, 1], target.motion.frames[:, 4, :, 1])
    x[:, 4] = .5*(x[:, 1]+x[:, 7])+.05*forward/np.linalg.norm(forward, axis=1, keepdims=True)
    event, = swivel(x, target.xyz, 60)["strict"]["windows"]
    assert event["part"] == "left_leg" and event["peak_deg"] > 168.
    row = measure(robot, poses, 60)["limbs"]["left_leg"]
    assert row["negative"]["frames"] == row["near_limit"]["frames"] == 0
    assert row["zero_above_40mm"] == len(poses)
    assert row["zero_lever_mm"]["p50"] == pytest.approx(41.906, abs=.001)
    assert row["corrected_lever_mm"]["max"] < 1.e-8
    assert row["ankle_delta_mm"]["max"] == 0.


def test_keep_all_other_joints_matching_full_forward_and_rotate_zero_offset_into_actual_plane(rig):
    robot, m = rig
    n = 11
    q = np.tile(robot.bind_qpos, (n, 1))
    rand = np.random.default_rng(173)
    q[:, :3] = rand.normal(size=(n, 3))
    q[:, 3:7] = Rotation.random(n, rng=rand).as_quat(scalar_first=True)
    q[:, 7:19] = rand.uniform(-.20, .20, size=(n, 12))
    q[:, 10] = np.linspace(-.07, 2., n)
    q[:, 16] = np.linspace(2., -.07, n)
    readings = trace(robot, q)
    data = mujoco.MjData(m)
    for side in ("left", "right"):
        row = readings[side+"_leg"]
        index = m.joint(side+"_knee_joint").qposadr[0]

        def fk(p):
            data.qpos[:] = p
            mujoco.mj_forward(m, data)
            hip, knee, ankle = [data.body(side+"_"+b+"_link").xpos.copy() for b in ("hip_pitch", "knee", "ankle_roll")]
            axis = (ankle-hip)/np.linalg.norm(ankle-hip)
            offset = np.cross(axis, np.cross(knee-hip, axis))
            return axis, offset, ankle

        for i, p in enumerate(q):
            neutral = p.copy()
            neutral[index] = 0.
            a, u, x = fk(neutral)
            b, v, y = fk(p)
            rot, _ = Rotation.align_vectors(b, a)
            assert row["actual_lever_mm"][i] == pytest.approx(1000.*np.linalg.norm(v))
            assert row["zero_lever_mm"][i] == pytest.approx(1000.*np.linalg.norm(u))
            assert row["ankle_delta_mm"][i] == pytest.approx(1000.*np.linalg.norm(x-y))
            assert row["corrected_lever_mm"][i] == pytest.approx(1000.*np.linalg.norm(v-rot.apply(u)))


def test_invalid_fps_shape_and_non_finite(rig):
    robot, m = rig
    for fps in (0., -1., np.nan, np.inf):
        with pytest.raises(ValueError):
            measure(robot, robot.bind_qpos[None], fps)
    for bad in (np.empty((0, m.nq)), robot.bind_qpos, robot.bind_qpos[None, 1:], np.full((2, m.nq), np.nan)):
        with pytest.raises(ValueError):
            measure(robot, bad, 120.)
