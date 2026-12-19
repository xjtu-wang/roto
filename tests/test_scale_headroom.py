"""Hinge near-limit intervals in physical time, independent of export frequency."""
import json

import mujoco
import numpy as np
import pytest

from roto import kin, load_robot
from roto.scale.headroom import measure

LEFT = "left_shoulder_pitch_joint"
RIGHT = "right_shoulder_pitch_joint"


@pytest.fixture(scope="module")
def g1():
    robot = load_robot("unitree_g1")
    return kin.load_model(robot.model_path), robot.bind_qpos


def at_bound(m, q, name, margin_deg, *, upper=True):
    joint = m.joint(name)
    q[:, joint.qposadr[0]] = joint.range[int(upper)] + (-1. if upper else 1.)*np.deg2rad(margin_deg)


@pytest.mark.parametrize("fps", [1., 30., 60., 120.])
def test_entry_exit_and_time_fraction(g1, fps):
    m, bind = g1
    t = np.arange(round(4*fps)+1)/fps
    q = np.tile(bind, (len(t), 1))
    at_bound(m, q, LEFT, np.interp(t, np.arange(5), [6., 2., 1., 2., 6.]))
    original = q.copy()
    result = measure(m, q, fps)
    json.dumps(result, allow_nan=False)
    np.testing.assert_array_equal(q, original)
    assert len(result["joints"]) == 29
    assert result["duration_s"] == 4.
    assert result["worst_joint"] == result["min_joint"] == LEFT
    assert result["min_deg"] == pytest.approx(1.)
    assert result["longest_s"] == pytest.approx(2.5)
    assert result["any_fraction"] == pytest.approx(.625)
    row = result["joints"][LEFT]
    assert row["start_s"] == pytest.approx(.75)
    assert row["stop_s"] == pytest.approx(3.25)
    assert row["longest_side"] == row["side"] == "upper"
    assert row["lower"]["fraction"] == 0.
    assert row["upper"]["fraction"] == pytest.approx(.625)
    if fps == 1.:
        assert row["frame_fraction"] == pytest.approx(.6)
    # Just touching a boundary for one instant contributes no duration to a positive-time trajectory.
    assert result["tighter"]["1"]["any_fraction"] == 0.
    assert result["tighter"]["1"]["any_frame_fraction"] == pytest.approx(1./len(t))
    assert result["tighter"]["0.1"]["worst_joint"] is None


def test_overlapping_joints_and_violations(g1):
    m, bind = g1
    q = np.tile(bind, (5, 1))
    at_bound(m, q, LEFT, [-.2, 1., 1., 5., 5.], upper=False)  # 0..2.5
    at_bound(m, q, RIGHT, [5., 5., 1., 1., 2.])           # 1.5..4
    result = measure(m, q, 1.)
    assert result["min_joint"] == LEFT
    assert result["min_deg"] == pytest.approx(-.2)
    assert result["any_longest_s"] == result["any_seconds"] == 4.
    assert result["any_fraction"] == 1.
    assert result["longest_s"] == pytest.approx(2.5)
    left, right = (result["joints"][name] for name in (LEFT, RIGHT))
    assert left["side"] == left["longest_side"] == "lower"
    assert right["longest_side"] == "upper"
    assert left["fraction"] + right["fraction"] == pytest.approx(1.25)


def test_opposite_hinge_bounds_have_an_interior_gap(g1):
    m, bind = g1
    q = np.tile(bind, (2, 1))
    q[:, m.joint(LEFT).qposadr[0]] = m.joint(LEFT).range
    width = np.rad2deg(np.ptp(m.joint(LEFT).range))
    r = measure(m, q, 1.)["joints"][LEFT]
    assert r["frame_fraction"] == 1.
    assert r["fraction"] == pytest.approx(6./width)
    assert r["longest_s"] == pytest.approx(3./width)
    assert r["upper"]["seconds"] == pytest.approx(r["lower"]["seconds"])


def test_partial_runs_boundary_meet_and_constant_single_pose(g1):
    m, bind = g1
    q = np.tile(bind, (3, 1))
    at_bound(m, q, LEFT, [2., 4., 2.])
    at_bound(m, q, RIGHT, [4., 2., 4.])
    result = measure(m, q, 1.)
    assert result["any_fraction"] == pytest.approx(1.)
    assert result["any_longest_s"] == pytest.approx(2.)
    assert result["longest_s"] == pytest.approx(1.)
    assert result["joints"][LEFT]["longest_s"] == pytest.approx(.5)
    one = measure(m, q[:1].astype(np.float32), 120.)
    assert one["any_fraction"] == 1. and one["worst_joint"] == LEFT
    assert one["any_seconds"] == one["duration_s"] == one["longest_s"] == 0.
    clear = measure(m, bind[None], 60.)
    assert not clear["any_fraction"] and clear["worst_joint"] is None


def test_small_ranges_skip_unlimited_and_nonhinge_dofs():
    m = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody><body><geom type="sphere" size=".01"/>
        <joint name="slide" type="slide" range="-1 1"/>
        <joint name="wrap" axis="1 0 0" limited="false"/>
        <joint name="short" axis="0 1 0" range="-5 5"/>
        </body></worldbody></mujoco>""")
    q = np.zeros((3, m.nq))
    at_bound(m, q, "short", 2.)
    result = measure(m, q, 60.)
    assert list(result["joints"]) == ["short"]
    assert result["joints"]["short"]["threshold_deg"] == pytest.approx(2.)
    assert result["any_fraction"] == 1.
    assert result["tighter"]["1"]["any_fraction"] == 0.


def test_invalid_clock_and_poses(g1):
    m, bind = g1
    for fps in (0., np.inf, -30.):
        with pytest.raises(ValueError):
            measure(m, bind[None], fps)
    for q in (np.empty((0, m.nq)), np.full((2, m.nq), np.nan), bind, bind[None, 1:]):
        with pytest.raises(ValueError):
            measure(m, q, 120.)
